from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from dihong.benchmark import codebase_hash, prediction_oracle


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify(artifact_dir: Path) -> dict[str, Any]:
    contract_file = read_json(artifact_dir / "contract.json")
    contract = contract_file["contract"]
    identity = contract_file["identity"]
    summary = read_json(artifact_dir / "summary.json")
    workload = read_json(artifact_dir / "workload.json")
    raw = read_jsonl(artifact_dir / "raw_samples.jsonl")
    warmup = read_jsonl(artifact_dir / "warmup_samples.jsonl")
    checks: list[dict[str, Any]] = []
    errors: list[str] = []

    def check(name: str, condition: bool, details: Any = None) -> None:
        checks.append({"name": name, "passed": bool(condition), "details": details})

    sample_count = int(summary["sample_count_per_side_per_experiment"])
    experiment_count = len(contract["comparisons"])
    expected_formal = experiment_count * 2 * sample_count
    expected_warmup = experiment_count * 2 * int(contract["warmup"])
    check("formal row count", len(raw) == expected_formal, {"actual": len(raw), "expected": expected_formal})
    check("warmup row count", len(warmup) == expected_warmup, {"actual": len(warmup), "expected": expected_warmup})
    check("workload row count", len(workload) == sample_count, len(workload))
    check("identity is consistent", identity == summary["identity"])
    check("all oracle self-tests passed", all(summary["oracle_self_test"].values()), summary["oracle_self_test"])
    check("measured source identity", codebase_hash(ROOT) == identity["codebase_sha256"], identity["codebase_sha256"])
    check(
        "runtime config identity",
        hashlib.sha256((ROOT / "config" / "bootstrap.json").read_bytes()).hexdigest()
        == identity["runtime_config_sha256"],
    )
    check(
        "benchmark contract identity",
        hashlib.sha256((ROOT / "config" / "benchmark.json").read_bytes()).hexdigest()
        == identity["benchmark_contract_sha256"],
    )
    check("formal execution sequence", [row["execution_sequence"] for row in raw] == list(range(1, len(raw) + 1)))
    check("warmup phases", all(row["phase"] == "warmup" for row in warmup))
    check("formal phases", all(row["phase"] == "formal" for row in raw))

    oracle_checked = 0
    memory_samples = 0
    for phase, records in (("formal", raw), ("warmup", warmup)):
        for row in records:
            index = int(row["sample_index"])
            if not 0 <= index < len(workload):
                errors.append(f"{phase}: invalid workload index {index}")
                continue
            item = workload[index]
            if row["features"] != item["features"]:
                errors.append(f"{phase}/{index}: features differ from frozen workload")
            expected_valid, _ = prediction_oracle(
                item["reference"],
                row["output"],
                float(contract["oracle"]["absolute_tolerance"]),
                bool(contract["oracle"]["required_knowledge_usage"]),
            )
            oracle_checked += 1
            if bool(row["valid"]) != expected_valid:
                errors.append(f"{phase}/{index}/{row['side']}: recorded validity differs from independent oracle")
            for key, value in row["knowledge_delta"].items():
                if not isinstance(value, int) or value < 0:
                    errors.append(f"{phase}/{index}: invalid knowledge delta {key}={value}")
            for field in ("memory_before", "memory_after"):
                memory_samples += 1
                if row[field].get("supported") is not True:
                    errors.append(f"{phase}/{index}/{row['side']}: unsupported {field}")
    check("every output independently rechecked", oracle_checked == len(raw) + len(warmup), oracle_checked)
    check("all quality oracles passed", all(row["valid"] for row in raw + warmup))
    check("all Windows memory samples supported", memory_samples == 2 * (len(raw) + len(warmup)) and not any("memory_" in error for error in errors), memory_samples)

    for experiment in contract["comparisons"]:
        name = experiment["experiment"]
        experiment_rows = [row for row in raw if row["experiment"] == name]
        summary_row = next(row for row in summary["experiments"] if row["experiment"] == name)
        for index in range(sample_count):
            pair = [row for row in experiment_rows if row["sample_index"] == index]
            if len(pair) != 2 or {row["side"] for row in pair} != {"baseline", "candidate"}:
                errors.append(f"{name}/{index}: missing or duplicate pair")
                continue
            pair.sort(key=lambda row: row["execution_sequence"])
            expected_first = "baseline" if index % 2 == 0 else "candidate"
            if pair[0]["side"] != expected_first:
                errors.append(f"{name}/{index}: alternating order violated")
        for side in ("baseline", "candidate"):
            rows = [row for row in experiment_rows if row["side"] == side]
            actual = {
                key: sum(row["knowledge_delta"][key] for row in rows)
                for key in ("load_count", "hit_count", "eviction_count")
            }
            if actual != summary_row[side]["knowledge"]:
                errors.append(f"{name}/{side}: resource totals differ from summary")
            expected = summary_row["resource_checks"][side]["expected"]
            check(
                f"{name}/{side} resource expectation",
                all(actual[key] == value for key, value in expected.items()),
                {"actual": actual, "expected_subset": expected},
            )
        check(f"{name} has no excluded pairs", summary_row["excluded_pair_count"] == 0)

    check("no invalid formal samples", summary["status"] == "BASELINE_ESTABLISHED" and all(row["valid"] for row in raw))
    check("no invalid warmup samples", summary["warmup_invalid_count"] == 0 and all(row["valid"] for row in warmup))
    check("all per-row audits", not errors, errors)
    result = {
        "status": "PASS" if all(item["passed"] for item in checks) and not errors else "FAIL",
        "artifact_directory": str(artifact_dir.resolve()),
        "formal_rows": len(raw),
        "warmup_rows": len(warmup),
        "independent_oracle_checks": oracle_checked,
        "memory_samples_checked": memory_samples,
        "checks": checks,
        "errors": errors,
        "scope": "Artifact/internal-contract verification only; not an LLM performance or quality validation.",
    }
    (artifact_dir / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python tests/verify_benchmark_artifacts.py <artifact-directory>")
        return 2
    result = verify(Path(sys.argv[1]))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
