"""Independent persistence and numerical checks for the native demo artifact."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

EXPECTED_EXPERTS = ["L1", "L2", "L3", "L4", "L5", "L6", "L7A", "L7B"]
EXPECTED_KNOWLEDGE = {
    "识/语/数学/代数/线性/仿射/偏置",
    "识/语/数学/代数/线性/仿射/缩放",
}


def verify(artifact: Path) -> dict:
    result = json.loads((artifact / "result.json").read_text(encoding="utf-8"))
    checks = {
        "status_is_pass": result["status"] == "PASS",
        "all_embedded_checks_pass": all(result["checks"].values()),
        "exact_selected_path": [item["name"] for item in result["selected"]]
        == EXPECTED_EXPERTS,
        "exact_selected_levels": [item["level"] for item in result["selected"]]
        == [1, 2, 3, 4, 5, 6, 7, 7],
        "all_scores_zero": all(item["score"] == 0.0 for item in result["selected"]),
        "global_weights_equal": all(
            math.isclose(item["weight"], 1.0 / 8.0, abs_tol=1e-12)
            for item in result["selected"]
        ),
        "global_weights_sum_to_one": math.isclose(
            math.fsum(item["weight"] for item in result["selected"]), 1.0, abs_tol=1e-12
        ),
        "actual_expert_counts_not_fixed_at_cap": all(
            item["actual_parameters"] == 14 for item in result["selected"]
        ),
        "actual_knowledge_counts_not_fixed_at_cap": all(
            use["actual_parameters"] == 2 for use in result["knowledge_usage"]
        ),
        "exact_knowledge_addresses": {
            use["address"] for use in result["knowledge_usage"]
        }
        == EXPECTED_KNOWLEDGE,
        "two_knowledge_uses": len(result["knowledge_usage"]) == 2,
        "independently_recomputed_output": all(
            math.isclose(actual, expected, abs_tol=1e-12)
            for actual, expected in zip(result["output"], (1.075, -0.95), strict=True)
        ),
        "eight_graph_nodes": len(result["knowledge_graph"]) == 8,
        "training_not_falsely_claimed": "knowledge pretraining" in result["not_yet_claimed"],
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "check_count": len(checks),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_native_artifact.py ARTIFACT_DIRECTORY")
    artifact = Path(sys.argv[1])
    report = verify(artifact)
    (artifact / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 1)
