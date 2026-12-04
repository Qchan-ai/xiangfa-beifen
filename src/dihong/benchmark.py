from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .contracts import ExpertContext, ExpertResult
from .demo import make_agenda
from .experts import Expert, build_bootstrap_experts
from .knowledge import KnowledgePool, KnowledgeSlice
from .meeting import EventLog, ExpertRegistry, MeetingRunner
from .process import process_memory_sample
from .quality import reports_passed, run_gates


@dataclass
class RuntimeParts:
    config: dict[str, Any]
    knowledge: KnowledgeSlice
    pool: KnowledgePool
    registry: ExpertRegistry
    experts: dict[str, Expert]


def build_parts(config: dict[str, Any]) -> RuntimeParts:
    pool_config = config.get("pool", {})
    pool = KnowledgePool(
        active_budget_bytes=pool_config.get("active_budget_bytes"),
        per_expert_claim_parameters=pool_config.get("per_expert_claim_parameters"),
        protection_window_s=float(pool_config.get("protection_window_s", 0.0)),
    )
    knowledge_items = [KnowledgeSlice.from_dict(item) for item in config["knowledge"]]
    for item in knowledge_items:
        pool.register(item)
    knowledge = knowledge_items[0]
    registry = ExpertRegistry()
    experts: dict[str, Expert] = {}
    for expert in build_bootstrap_experts(
        pool,
        knowledge.slice_id,
        knowledge.version,
        float(config["minimum_margin"]),
    ):
        registry.register(expert)
        experts[expert.contract.expert_id] = expert
    return RuntimeParts(config, knowledge, pool, registry, experts)


def reference_prediction(features: list[float], knowledge: KnowledgeSlice) -> dict[str, Any]:
    """Independent scalar reference used as the common correctness oracle."""
    weights = knowledge.parameters["weights"]
    bias = knowledge.parameters["bias"]
    labels = knowledge.parameters["class_names"]
    logits: list[float] = []
    for row, offset in zip(weights, bias):
        total = float(offset)
        for index, feature in enumerate(features):
            total += float(row[index]) * feature
        logits.append(total)
    largest = max(logits)
    weights_exp = [math.exp(item - largest) for item in logits]
    normalizer = sum(weights_exp)
    probabilities = [item / normalizer for item in weights_exp]
    winner = labels[max(range(len(logits)), key=lambda index: logits[index])]
    ordered = sorted(logits, reverse=True)
    return {
        "label": winner,
        "logits": logits,
        "probabilities": probabilities,
        "margin": ordered[0] - ordered[1],
    }


def generate_workload(knowledge: KnowledgeSlice, count: int, minimum_margin: float) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("The benchmark requires at least one sample")
    workload: list[dict[str, Any]] = []
    for index in range(count):
        family = index % 3
        scale = index // 3
        if family == 0:
            features = [-1.0 - 0.05 * (scale % 5), 0.02 * ((scale // 5) % 5 - 2)]
        elif family == 1:
            features = [0.8 + 0.02 * (scale % 5), -1.4 - 0.02 * ((scale // 5) % 5)]
        else:
            features = [0.5 + 0.05 * (scale % 5), 0.2 + 0.05 * ((scale // 5) % 5)]
        features = [round(value, 6) for value in features]
        reference = reference_prediction(features, knowledge)
        if reference["margin"] < minimum_margin:
            raise ValueError(f"Deterministic workload fell below its registered margin at index {index}")
        workload.append({"sample_index": index, "family": family, "features": features, "reference": reference})
    return workload


def prediction_oracle(
    expected: dict[str, Any],
    actual: Any,
    tolerance: float,
    require_knowledge_usage: bool,
) -> tuple[bool, str]:
    if not isinstance(actual, dict):
        return False, "actual output is not an object"
    if actual.get("audit_passed") is not True:
        return False, "domain audit did not pass"
    if actual.get("label") != expected["label"]:
        return False, "label differs from the reference"
    for key in ("logits", "probabilities"):
        observed = actual.get(key)
        wanted = expected[key]
        if not isinstance(observed, list) or len(observed) != len(wanted):
            return False, f"{key} length differs from the reference"
        for left, right in zip(observed, wanted):
            if not isinstance(left, (int, float)) or not math.isclose(
                float(left), float(right), rel_tol=0.0, abs_tol=tolerance
            ):
                return False, f"{key} differs from the reference"
    usage = actual.get("knowledge_usage")
    if require_knowledge_usage and (
        not isinstance(usage, list) or not usage or any(item.get("ablated") for item in usage)
    ):
        return False, "real knowledge-parameter usage is missing or ablated"
    return True, "match"


def oracle_self_test(reference: dict[str, Any], tolerance: float) -> dict[str, Any]:
    equivalent = copy.deepcopy(reference)
    equivalent["audit_passed"] = True
    equivalent["knowledge_usage"] = [{"ablated": False}]
    incorrect = copy.deepcopy(equivalent)
    incorrect["logits"][0] += 1.0
    wrong_label = copy.deepcopy(equivalent)
    wrong_label["label"] = "mutant"
    return {
        "equivalent_candidate_passed": prediction_oracle(reference, equivalent, tolerance, True)[0],
        "incorrect_logits_failed": not prediction_oracle(reference, incorrect, tolerance, True)[0],
        "incorrect_label_failed": not prediction_oracle(reference, wrong_label, tolerance, True)[0],
        "missing_knowledge_failed": not prediction_oracle(
            reference, {**equivalent, "knowledge_usage": []}, tolerance, True
        )[0],
    }


def _enforce_quality(result: ExpertResult, contract: Any, gates: tuple[str, ...]) -> None:
    all_gates = tuple(dict.fromkeys(gates + (("knowledge_participation",) if contract.recall.refs else ())))
    reports = run_gates(all_gates, result, contract)
    if not reports_passed(reports):
        raise RuntimeError(f"Quality gate rejected {contract.expert_id}: {reports}")


def fixed_call(parts: RuntimeParts, features: list[float]) -> dict[str, Any]:
    validator = parts.experts["feature_validator"]
    classifier = parts.experts["shared_affine_classifier"]
    auditor = parts.experts["prediction_auditor"]
    checked = validator.run({"features": features}, ExpertContext("fixed", "check", 1))
    _enforce_quality(checked, validator.contract, ("non_empty", "finite_numeric"))
    predicted = classifier.run(
        {"features": checked.value["features"]}, ExpertContext("fixed", "classify", 1)
    )
    _enforce_quality(predicted, classifier.contract, ("non_empty", "finite_numeric"))
    audited = auditor.run({"prediction": predicted.value}, ExpertContext("fixed", "audit", 1))
    _enforce_quality(audited, auditor.contract, ("non_empty", "finite_numeric", "audit_pass"))
    return {
        **predicted.value,
        "audit_passed": audited.value["passed"],
        "knowledge_usage": predicted.knowledge_usage,
    }


def meeting_call(parts: RuntimeParts, features: list[float]) -> dict[str, Any]:
    event_log = EventLog(meeting_id=uuid.uuid4().hex)
    runner = MeetingRunner(parts.registry, event_log, pool=parts.pool)
    result = runner.run("benchmark numeric classification", make_agenda(features), final_node="audit")
    predicted = result.assert_active("classify")
    audited = result.assert_active("audit")
    return {
        **predicted.value,
        "audit_passed": audited.value["passed"],
        "knowledge_usage": predicted.knowledge_usage,
        "event_count": len(event_log.events),
    }


def measure_side(
    kind: str,
    parts: RuntimeParts,
    item: dict[str, Any],
    oracle_config: dict[str, Any],
) -> dict[str, Any]:
    memory_before = process_memory_sample()
    loads_before = parts.pool.load_count
    hits_before = parts.pool.hit_count
    evictions_before = parts.pool.eviction_count
    wall_before = time.perf_counter()
    cpu_before = time.process_time()
    output: Any = None
    error: str | None = None
    try:
        if kind == "fixed_cold":
            output = fixed_call(parts, item["features"])
        elif kind in {"meeting_cold", "meeting_shared"}:
            output = meeting_call(parts, item["features"])
        else:
            raise ValueError(f"Unknown benchmark side: {kind}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    wall_ms = (time.perf_counter() - wall_before) * 1000.0
    cpu_ms = (time.process_time() - cpu_before) * 1000.0
    memory_after = process_memory_sample()
    if error:
        valid, reason = False, error
    else:
        valid, reason = prediction_oracle(
            item["reference"],
            output,
            float(oracle_config["absolute_tolerance"]),
            bool(oracle_config["required_knowledge_usage"]),
        )
    working_set_delta = None
    if memory_before.get("supported") and memory_after.get("supported"):
        working_set_delta = memory_after["working_set_bytes"] - memory_before["working_set_bytes"]
    return {
        "kind": kind,
        "sample_index": item["sample_index"],
        "family": item["family"],
        "features": item["features"],
        "valid": valid,
        "reason": reason,
        "wall_ms": wall_ms,
        "cpu_ms": cpu_ms,
        "output": output,
        "knowledge_delta": {
            "load_count": parts.pool.load_count - loads_before,
            "hit_count": parts.pool.hit_count - hits_before,
            "eviction_count": parts.pool.eviction_count - evictions_before,
        },
        "knowledge_totals_after": parts.pool.stats(),
        "memory_before": memory_before,
        "memory_after": memory_after,
        "working_set_delta_bytes_context_only": working_set_delta,
    }


def quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a quantile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_median_difference(
    baseline: list[float], candidate: list[float], resamples: int, seed: int
) -> dict[str, Any]:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Paired bootstrap requires equally sized non-empty samples")
    differences = [old - new for old, new in zip(baseline, candidate)]
    rng = random.Random(seed)
    distribution: list[float] = []
    for _ in range(resamples):
        sample = [differences[rng.randrange(len(differences))] for _ in differences]
        distribution.append(statistics.median(sample))
    return {
        "difference": "baseline - candidate; positive means lower candidate wall/CPU time",
        "paired_n": len(differences),
        "median_difference": statistics.median(differences),
        "bootstrap_95_interval": [quantile(distribution, 0.025), quantile(distribution, 0.975)],
        "method": "paired percentile bootstrap of the median difference",
        "resamples": resamples,
        "seed": seed,
        "raw_paired_differences": differences,
        "performance_acceptance": "not attempted; descriptive baseline only",
    }


def distribution_summary(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "p95": quantile(values, 0.95),
    }


def codebase_hash(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted((root / "src" / "dihong").glob("*.py")) + [root / "config" / "bootstrap.json"]
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _side_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    memory_deltas = [
        float(record["working_set_delta_bytes_context_only"])
        for record in records
        if record["working_set_delta_bytes_context_only"] is not None
    ]
    return {
        "samples": len(records),
        "valid_samples": sum(1 for record in records if record["valid"]),
        "invalid_samples": [
            {"sample_index": record["sample_index"], "reason": record["reason"]}
            for record in records if not record["valid"]
        ],
        "wall_ms": distribution_summary([float(record["wall_ms"]) for record in records]),
        "cpu_ms": distribution_summary([float(record["cpu_ms"]) for record in records]),
        "cpu_zero_fraction": sum(1 for record in records if float(record["cpu_ms"]) == 0.0) / len(records),
        "knowledge": {
            "load_count": sum(record["knowledge_delta"]["load_count"] for record in records),
            "hit_count": sum(record["knowledge_delta"]["hit_count"] for record in records),
            "eviction_count": sum(record["knowledge_delta"]["eviction_count"] for record in records),
        },
        "working_set_delta_bytes_context_only": (
            distribution_summary(memory_deltas) if memory_deltas else {"supported": False}
        ),
    }


def _resource_expectation(experiment: str, side: str, samples: int) -> dict[str, int]:
    if experiment == "framework_overhead":
        return {"load_count": samples, "hit_count": 0}
    if side == "baseline":
        return {"load_count": samples, "hit_count": 0}
    return {"load_count": 1, "hit_count": samples - 1}


def summarize_experiment(
    experiment: dict[str, Any],
    records: list[dict[str, Any]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    name = experiment["experiment"]
    baseline_name = experiment["baseline"]
    candidate_name = experiment["candidate"]
    baseline = [record for record in records if record["experiment"] == name and record["side"] == "baseline"]
    candidate = [record for record in records if record["experiment"] == name and record["side"] == "candidate"]
    baseline.sort(key=lambda record: record["sample_index"])
    candidate.sort(key=lambda record: record["sample_index"])
    paired = [
        (old, new) for old, new in zip(baseline, candidate)
        if old["valid"] and new["valid"]
    ]
    invalid_count = sum(1 for record in baseline + candidate if not record["valid"])
    measurements = {}
    for offset, metric in enumerate(("wall_ms", "cpu_ms")):
        measurements[metric] = bootstrap_median_difference(
            [float(old[metric]) for old, _ in paired],
            [float(new[metric]) for _, new in paired],
            resamples,
            seed + offset,
        ) if paired else {"status": "no valid paired samples"}
    baseline_summary = _side_summary(baseline)
    candidate_summary = _side_summary(candidate)
    resource_checks = {
        "baseline": {
            "expected": _resource_expectation(name, "baseline", len(baseline)),
            "actual": baseline_summary["knowledge"],
        },
        "candidate": {
            "expected": _resource_expectation(name, "candidate", len(candidate)),
            "actual": candidate_summary["knowledge"],
        },
    }
    cpu_resolution_ms = time.get_clock_info("process_time").resolution * 1000.0
    largest_cpu_median = max(
        float(baseline_summary["cpu_ms"]["median"]),
        float(candidate_summary["cpu_ms"]["median"]),
    )
    measurements["cpu_ms"]["resolution_limited"] = (
        largest_cpu_median < 10.0 * cpu_resolution_ms
        or max(baseline_summary["cpu_zero_fraction"], candidate_summary["cpu_zero_fraction"]) >= 0.5
    )
    measurements["cpu_ms"]["reported_timer_resolution_ms"] = cpu_resolution_ms
    measurements["cpu_ms"]["zero_fraction"] = {
        "baseline": baseline_summary["cpu_zero_fraction"],
        "candidate": candidate_summary["cpu_zero_fraction"],
    }
    if measurements["cpu_ms"]["resolution_limited"]:
        measurements["cpu_ms"]["interpretation"] = (
            "Per-call CPU durations have majority zero quantisation or are below ten reported timer ticks; "
            "they are retained as raw values but are not quantitative CPU conclusions."
        )
    resources_ok = all(
        check["actual"]["load_count"] == check["expected"]["load_count"]
        and check["actual"]["hit_count"] == check["expected"]["hit_count"]
        for check in resource_checks.values()
    )
    status = "BASELINE_ESTABLISHED" if invalid_count == 0 and resources_ok and len(paired) == len(baseline) else "EVIDENCE_REQUIRED"
    return {
        "experiment": name,
        "comparison_axis": experiment["axis"],
        "baseline_kind": baseline_name,
        "candidate_kind": candidate_name,
        "status": status,
        "invalid_sample_count": invalid_count,
        "paired_sample_count": len(paired),
        "excluded_pair_count": len(baseline) - len(paired),
        "baseline": baseline_summary,
        "candidate": candidate_summary,
        "resource_checks": resource_checks,
        "measurements": measurements,
        "interpretation_limit": "Numerical toy workload on this process only; no LLM or cross-hardware performance claim.",
    }


def run_benchmark(
    root: Path,
    output_dir: Path,
    samples: int | None = None,
    bootstrap_resamples: int | None = None,
) -> dict[str, Any]:
    runtime_config_path = root / "config" / "bootstrap.json"
    contract_path = root / "config" / "benchmark.json"
    runtime_config = json.loads(runtime_config_path.read_text(encoding="utf-8"))
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    sample_count = samples if samples is not None else int(contract["samples"])
    resamples = bootstrap_resamples if bootstrap_resamples is not None else int(contract["bootstrap_resamples"])
    if resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to mix benchmark artifacts in a non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    template_parts = build_parts(runtime_config)
    workload = generate_workload(
        template_parts.knowledge,
        sample_count,
        float(contract["workload_minimum_margin"]),
    )
    self_test = oracle_self_test(
        workload[0]["reference"], float(contract["oracle"]["absolute_tolerance"])
    )
    if not all(self_test.values()):
        raise RuntimeError(f"Oracle self-test failed: {self_test}")

    formal_records: list[dict[str, Any]] = []
    warmup_records: list[dict[str, Any]] = []
    execution_sequence = 0
    for experiment in contract["comparisons"]:
        sides = (("baseline", experiment["baseline"]), ("candidate", experiment["candidate"]))
        # Warmups are saved and use separate pools, so they cannot prepopulate formal shared state.
        for side_name, kind in sides:
            warm_shared = build_parts(runtime_config) if kind == "meeting_shared" else None
            for index in range(int(contract["warmup"])):
                item = workload[index % len(workload)]
                parts = warm_shared if warm_shared is not None else build_parts(runtime_config)
                record = measure_side(kind, parts, item, contract["oracle"])
                record.update({"experiment": experiment["experiment"], "side": side_name, "phase": "warmup"})
                warmup_records.append(record)
        formal_shared = build_parts(runtime_config) if experiment["candidate"] == "meeting_shared" else None
        for item in workload:
            ordered_sides = sides if item["sample_index"] % 2 == 0 else tuple(reversed(sides))
            for side_name, kind in ordered_sides:
                execution_sequence += 1
                parts = formal_shared if kind == "meeting_shared" and formal_shared is not None else build_parts(runtime_config)
                record = measure_side(kind, parts, item, contract["oracle"])
                record.update({
                    "experiment": experiment["experiment"],
                    "side": side_name,
                    "phase": "formal",
                    "execution_sequence": execution_sequence,
                })
                formal_records.append(record)

    experiment_summaries = [
        summarize_experiment(
            experiment,
            formal_records,
            resamples,
            int(contract["seed"]) + index * 1000,
        )
        for index, experiment in enumerate(contract["comparisons"])
    ]
    identity = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "codebase_sha256": codebase_hash(root),
        "runtime_config_sha256": hashlib.sha256(runtime_config_path.read_bytes()).hexdigest(),
        "benchmark_contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": "Python standard library only",
        "reported_clock_resolution_s": {
            "perf_counter": time.get_clock_info("perf_counter").resolution,
            "process_time": time.get_clock_info("process_time").resolution,
        },
    }
    summary = {
        "identity": identity,
        "status": (
            "BASELINE_ESTABLISHED"
            if all(item["status"] == "BASELINE_ESTABLISHED" for item in experiment_summaries)
            and all(record["valid"] for record in warmup_records)
            else "EVIDENCE_REQUIRED"
        ),
        "sample_count_per_side_per_experiment": sample_count,
        "warmup_count_per_side_per_experiment": int(contract["warmup"]),
        "oracle_self_test": self_test,
        "warmup_invalid_count": sum(1 for record in warmup_records if not record["valid"]),
        "experiments": experiment_summaries,
        "interpretation_limit": contract["timing"]["performance_verdict"],
    }

    (output_dir / "contract.json").write_text(
        json.dumps({"identity": identity, "contract": contract}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    (output_dir / "workload.json").write_text(
        json.dumps(workload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for name, records in (("raw_samples.jsonl", formal_records), ("warmup_samples.jsonl", warmup_records)):
        (output_dir / name).write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8", newline="\n",
        )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (output_dir / "REPORT.md").write_text(render_report(summary), encoding="utf-8", newline="\n")
    return summary


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# 帝鸿第二阶段数值基线",
        "",
        f"- 状态：{summary['status']}",
        f"- 每组每侧正式样本：{summary['sample_count_per_side_per_experiment']}",
        f"- Oracle 自检：{summary['oracle_self_test']}",
        "- 本报告只做机制基线，不作大模型性能或优化 ACCEPT 结论。",
        "",
        "| 对照 | 基线中位 wall ms | 候选中位 wall ms | 基线−候选中位差 [95% bootstrap] | 基线装/命中 | 候选装/命中 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary["experiments"]:
        measurement = item["measurements"]["wall_ms"]
        if "bootstrap_95_interval" not in measurement:
            lines.append(
                f"| {item['experiment']} | n/a | n/a | 无有效配对，不能计算 | "
                f"{item['baseline']['knowledge']['load_count']}/{item['baseline']['knowledge']['hit_count']} | "
                f"{item['candidate']['knowledge']['load_count']}/{item['candidate']['knowledge']['hit_count']} |"
            )
            continue
        interval = measurement["bootstrap_95_interval"]
        lines.append(
            f"| {item['experiment']} | {item['baseline']['wall_ms']['median']:.6f} | "
            f"{item['candidate']['wall_ms']['median']:.6f} | {measurement['median_difference']:.6f} "
            f"[{interval[0]:.6f}, {interval[1]:.6f}] | "
            f"{item['baseline']['knowledge']['load_count']}/{item['baseline']['knowledge']['hit_count']} | "
            f"{item['candidate']['knowledge']['load_count']}/{item['candidate']['knowledge']['hit_count']} |"
        )
    lines.extend([
        "",
        "差值为基线减候选；wall/CPU 为正值时表示候选耗时更低。区间只描述当前数值 workload，不能外推。",
        "逐次 process_time 若大量量化为零或低于十个系统报告 tick，只保留原值并标记有效分辨率不足，不据此作 CPU 结论。",
        "原始顺序、所有输出、失败原因、预热和逐次资源增量分别保存在 raw_samples.jsonl 与 warmup_samples.jsonl。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Dihong paired numerical baseline")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--samples", type=int)
    parser.add_argument("--bootstrap", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or args.root / "artifacts" / f"benchmark_{stamp}"
    summary = run_benchmark(args.root, output, args.samples, args.bootstrap)
    print(json.dumps({
        "status": summary["status"],
        "samples": summary["sample_count_per_side_per_experiment"],
        "output_directory": str(output.resolve()),
        "experiments": [
            {
                "experiment": item["experiment"],
                "status": item["status"],
                "wall": item["measurements"]["wall_ms"],
                "baseline_knowledge": item["baseline"]["knowledge"],
                "candidate_knowledge": item["candidate"]["knowledge"],
            }
            for item in summary["experiments"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
