"""Small executable proof of the current core, not a trained model benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from dihong.core.contracts import KnowledgeCatalog, KnowledgeRef, Package, PackageContract
from dihong.core.meeting import AgendaNode, ShortMeeting
from dihong.core.quality import quality_passed


def run_core_demo(output_directory: str | Path) -> dict:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    ref_v1 = KnowledgeRef("affine.bias", "v1", "demo")
    catalog = KnowledgeCatalog()
    catalog.register(ref_v1, (0.5, -0.25))

    neural = Package(
        PackageContract(
            package_id="delta",
            version="1",
            operator="affine_delta",
            output_kind="delta",
            output_target="hidden",
            combine="weighted_residual",
            position="hidden.residual",
            weight_by="router.demo",
            knowledge_refs=(ref_v1,),
            quality_gates=("non_empty", "finite_numeric", "knowledge_version", "task_oracle", "depth_honored"),
            compute_owner="neural",
            agenda_owner="host",
        ),
        {"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )
    semantic = Package(
        PackageContract(
            package_id="conclusion",
            version="1",
            operator="threshold_conclusion",
            output_kind="conclusion",
            output_target="answer",
            combine="candidate_only",
            depends_on=("delta",),
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="semantic",
            agenda_owner="host",
        ),
        {"threshold": 0.5},
    )
    nodes = [
        AgendaNode(
            "delta",
            neural,
            {"vector": (1.0, -1.0), "domain": "demo"},
            expected={"value": (0.5, -0.25), "state": (1.5, -1.25)},
        ),
        AgendaNode(
            "conclusion",
            semantic,
            {"score": {"$from": "delta", "path": "state.0"}, "domain": "demo"},
            expected={"value": {"label": "high", "score": 1.5}},
        ),
    ]
    result = ShortMeeting(catalog, agenda_card_version="core-short-v1").run("core-demo", nodes)
    final_value = result.final_value
    catalog.register(KnowledgeRef("affine.bias", "v2", "demo", supersedes="v1"), (0.8, -0.4))
    recheck_nodes = result.recheck_knowledge("affine.bias", "v2")
    checks = {
        "all_quality_checks_nonempty": all(
            report.checked_n > 0 for reports in result.quality.values() for report in reports
        ),
        "all_quality_gates_passed_at_execution": all(
            quality_passed(reports) for reports in result.quality.values()
        ),
        "knowledge_v1_evidence_present": any(
            "affine.bias/v1" in evidence for evidence in result.outputs["conclusion"].evidence
        ),
        "structured_output_not_delta": result.outputs["conclusion"].output_kind == "conclusion",
        "version_recheck_covers_descendants": recheck_nodes == ["delta", "conclusion"],
    }
    document = result.to_dict()
    document.update(
        {
            "schema": "dihong.core.short-meeting.v1",
            "status": "PASS" if all(checks.values()) else "FAIL",
            "final_value": final_value,
            "recheck_nodes": recheck_nodes,
            "public_case": {
                "vector": [1.0, -1.0],
                "weights": [0.0, 0.0, 0.0, 0.0],
                "bias": [0.0, 0.0],
                "knowledge_v1": [0.5, -0.25],
                "router_weight": 1.0,
                "threshold": 0.5,
            },
            "checks": checks,
        }
    )
    (output_path / "result.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "status": document["status"],
        "order": result.order,
        "final_value": final_value,
        "recheck_nodes": recheck_nodes,
        "checks": checks,
        "output": str(output_path / "result.json"),
    }


if __name__ == "__main__":
    print(json.dumps(run_core_demo(Path("artifacts/core_demo")), ensure_ascii=False, indent=2))
