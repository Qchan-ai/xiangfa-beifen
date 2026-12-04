"""Independent structural, numerical, and adversarial checks for dynamic manuals."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any


def _signature(manual: dict[str, Any]) -> str:
    payload = {"nodes": manual["nodes"], "final_node": manual["final_node"]}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def verify_document(document: dict[str, Any]) -> dict[str, bool]:
    optimized = document["optimized_decision"]
    rejected = document["rejected_decision"]
    replanned = document["replanned_decision"]
    active = document["active_manual"]
    final_runs = document["final_runs"]
    expected_finals = [
        {"label": "high", "score": 1.8},
        {"label": "low", "score": -1.2},
        {"label": "low", "score": 0.30000000000000004},
    ]
    active_by_id = {node["node_id"]: node for node in active["nodes"]}
    quality_reports = [
        report
        for run in final_runs
        for reports in run["quality"].values()
        for report in reports
    ]
    return {
        "schema_and_status": document["schema"] == "dihong.dynamic-manual.v1" and document["status"] == "PASS",
        "initial_plan_was_three_operators": optimized["baseline_evaluation"]["passed"]
        and optimized["baseline_evaluation"]["cost"] == 3.0
        and len(optimized["baseline_evaluation"]["case_results"]) == 3,
        "optimized_plan_was_two_operators_with_equal_quality": optimized["action"] == "promoted"
        and optimized["active_version"] == 2
        and optimized["candidate_evaluation"]["passed"]
        and optimized["candidate_evaluation"]["cost"] == 2.0
        and optimized["candidate_evaluation"]["quality"] == optimized["baseline_evaluation"]["quality"] == 1.0,
        "wrong_plan_was_fully_evaluated_and_rejected": rejected["action"] == "rejected"
        and rejected["active_version"] == 2
        and len(rejected["candidate_evaluation"]["case_results"]) == 3
        and sum("error" in case for case in rejected["candidate_evaluation"]["case_results"]) == 1
        and sum("result" in case for case in rejected["candidate_evaluation"]["case_results"]) == 2,
        "knowledge_change_blocked_old_manual": document["rechecked_manuals"] == ["demo-manual"],
        "model_replan_passed_with_v2": replanned["action"] == "promoted"
        and replanned["active_version"] == 4
        and replanned["candidate_evaluation"]["passed"]
        and replanned["candidate_evaluation"]["knowledge_versions"] == {"affine.bias": "v2"},
        "active_manual_content_and_signature": active["version"] == 4
        and active["created_by"] == "model_proposer"
        and list(active_by_id) == ["delta", "conclusion"]
        and active_by_id["conclusion"]["package"]["contract"]["depends_on"] == ["delta"]
        and active_by_id["delta"]["package"]["contract"]["knowledge_refs"][0]["version"] == "v2"
        and active["signature"] == _signature(active),
        "final_numeric_outputs_recomputed": [run["final_value"] for run in final_runs] == expected_finals,
        "final_quality_and_evidence_real": bool(quality_reports)
        and all(report["checked_n"] > 0 and report["passed"] for report in quality_reports)
        and all(
            any("affine.bias/v2" in evidence for evidence in run["outputs"]["conclusion"]["evidence"])
            for run in final_runs
        ),
        "logical_cost_not_wall_clock": "no wall-clock speed claim" in document["cost_semantics"],
    }


def adversarial_mutations_detected(document: dict[str, Any]) -> bool:
    promoted_bad_plan = copy.deepcopy(document)
    promoted_bad_plan["rejected_decision"]["action"] = "promoted"
    wrong_signature = copy.deepcopy(document)
    wrong_signature["active_manual"]["signature"] = "0" * 64
    wrong_output = copy.deepcopy(document)
    wrong_output["final_runs"][0]["final_value"]["score"] = 999.0
    missing_recheck = copy.deepcopy(document)
    missing_recheck["rechecked_manuals"] = []
    return all(
        not all(verify_document(mutated).values())
        for mutated in (promoted_bad_plan, wrong_signature, wrong_output, missing_recheck)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.artifact.read_text(encoding="utf-8"))
    checks = verify_document(document)
    checks["adversarial_mutations_detected"] = adversarial_mutations_detected(document)
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": [{"check": name, "passed": passed} for name, passed in checks.items()],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
