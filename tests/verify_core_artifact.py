"""Independently recompute and adversarially mutate the public core artifact."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any


def verify_document(document: dict[str, Any]) -> dict[str, bool]:
    case = document["public_case"]
    vector = case["vector"]
    weights = case["weights"]
    bias = case["bias"]
    knowledge = case["knowledge_v1"]
    size = len(vector)
    expected_delta = [
        math.fsum(weights[row * size + column] * vector[column] for column in range(size))
        + bias[row]
        + knowledge[row]
        for row in range(size)
    ]
    expected_state = [
        vector[index] + case["router_weight"] * expected_delta[index] for index in range(size)
    ]
    outputs = document["outputs"]
    quality_reports = [
        report for reports in document["quality"].values() for report in reports
    ]
    return {
        "status_and_short_meeting": document["status"] == "PASS" and document["short"] == 1,
        "agenda_order_and_dependencies": document["order"] == ["delta", "conclusion"]
        and document["dependencies"]["conclusion"] == ["delta"],
        "delta_recomputed": all(
            math.isclose(actual, expected, abs_tol=1e-12)
            for actual, expected in zip(outputs["delta"]["value"], expected_delta, strict=True)
        ),
        "state_recomputed": all(
            math.isclose(actual, expected, abs_tol=1e-12)
            for actual, expected in zip(outputs["delta"]["state"], expected_state, strict=True)
        ),
        "conclusion_recomputed": document["final_value"]
        == {"label": "high" if expected_state[0] >= case["threshold"] else "low", "score": expected_state[0]},
        "structured_output_split": outputs["conclusion"]["output_kind"] == "conclusion"
        and outputs["conclusion"]["state"] is None,
        "quality_was_real": bool(quality_reports)
        and all(report["checked_n"] > 0 and report["passed"] for report in quality_reports),
        "knowledge_evidence_inherited": any(
            "affine.bias/v1" in evidence for evidence in outputs["conclusion"]["evidence"]
        ),
        "knowledge_activation_auditable": outputs["delta"]["knowledge_usage"]
        == [
            {
                "knowledge_id": "affine.bias",
                "version": "v1",
                "step": 1,
                "evidence": "evidence://affine.bias/v1/step/1",
                "parameters": knowledge,
            }
        ],
        "version_recheck_is_cascading": document["recheck_nodes"] == ["delta", "conclusion"]
        and all(output["status"] == "needs_recheck" for output in outputs.values()),
    }


def _mutations_are_detected(document: dict[str, Any]) -> bool:
    wrong_delta = copy.deepcopy(document)
    wrong_delta["outputs"]["delta"]["value"][0] += 1.0
    zero_check = copy.deepcopy(document)
    zero_check["quality"]["delta"][0]["checked_n"] = 0
    missing_recheck = copy.deepcopy(document)
    missing_recheck["outputs"]["conclusion"]["status"] = "active"
    return all(
        not all(verify_document(mutated).values())
        for mutated in (wrong_delta, zero_check, missing_recheck)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.loads(args.artifact.read_text(encoding="utf-8"))
    checks = verify_document(document)
    checks["adversarial_mutations_detected"] = _mutations_are_detected(document)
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
