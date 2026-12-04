"""Public dynamic-manual proof using only native data and deterministic operators."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

from dihong.core.contracts import KnowledgeCatalog, KnowledgeRef, Package, PackageContract
from dihong.core.manual import (
    ExecutionManual,
    ManualGovernor,
    ManualRegistry,
    ManualValidator,
    NativeManualPlanner,
    PromotionPolicy,
    ValidationCase,
)
from dihong.core.meeting import AgendaNode


def _ref(version: str = "v1", supersedes: str = "") -> KnowledgeRef:
    return KnowledgeRef("affine.bias", version, "demo", supersedes=supersedes)


def _manual(include_noop: bool = True) -> ExecutionManual:
    delta = Package(
        PackageContract(
            package_id="delta", version="1", operator="affine_delta", output_kind="delta",
            output_target="hidden", combine="weighted_residual", position="hidden.residual",
            weight_by="router.demo", knowledge_refs=(_ref(),),
            quality_gates=("non_empty", "finite_numeric", "knowledge_version", "task_oracle", "depth_honored"),
            compute_owner="neural", agenda_owner="host",
        ),
        {"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )
    noop = Package(
        PackageContract(
            package_id="noop", version="1", operator="affine_delta", output_kind="delta",
            output_target="hidden", combine="weighted_residual", position="hidden.residual",
            weight_by="router.demo", depends_on=("delta",),
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="neural", agenda_owner="host",
        ),
        {"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )
    conclusion = Package(
        PackageContract(
            package_id="conclusion", version="1", operator="threshold_conclusion",
            output_kind="conclusion", output_target="answer", combine="candidate_only",
            depends_on=("noop" if include_noop else "delta",),
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="semantic", agenda_owner="host", online_mutable=("threshold",),
        ),
        {"threshold": 0.5},
    )
    nodes = [
        AgendaNode("delta", delta, {"vector": {"$input": "vector"}, "domain": {"$input": "domain"}}),
    ]
    if include_noop:
        nodes.append(
            AgendaNode(
                "noop", noop,
                {"vector": {"$from": "delta", "path": "state"}, "domain": {"$input": "domain"}},
            )
        )
    nodes.append(
        AgendaNode(
            "conclusion", conclusion,
            {
                "score": {"$from": "noop" if include_noop else "delta", "path": "state.0"},
                "domain": {"$input": "domain"},
            },
        )
    )
    return ExecutionManual(
        "demo-manual", 1, 0, tuple(nodes), "conclusion", "initial_author", "initial reusable manual"
    )


def _cases(version: str = "v1") -> tuple[ValidationCase, ...]:
    knowledge = {"v1": (0.5, -0.25), "v2": (0.8, -0.4)}[version]
    result = []
    for case_id, vector in (("high", (1.0, -1.0)), ("low", (-2.0, 0.25)), ("boundary", (-0.5, 2.0))):
        state = tuple(vector[index] + knowledge[index] for index in range(2))
        expectations = {
            "delta": {"value": knowledge, "state": state},
            "noop": {"value": (0.0, 0.0), "state": state},
            "conclusion": {"value": {"label": "high" if state[0] >= 0.5 else "low", "score": state[0]}},
        }
        result.append(
            ValidationCase(case_id, {"vector": vector, "domain": "demo"}, expectations)
        )
    return tuple(result)


def run_manual_demo(output_directory: str | Path) -> dict:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    catalog = KnowledgeCatalog()
    catalog.register(_ref(), (0.5, -0.25))
    registry = ManualRegistry()
    registry.register_initial(_manual())
    governor = ManualGovernor(
        registry, ManualValidator(catalog), PromotionPolicy(minimum_quality=1.0)
    )

    optimized = governor.improve("demo-manual", _cases("v1"), NativeManualPlanner())

    def wrong_threshold(manual: ExecutionManual, _baseline) -> ExecutionManual:
        draft = copy.deepcopy(manual)
        for node in draft.nodes:
            if node.node_id == "conclusion":
                node.package.parameters["threshold"] = 100.0
        draft.created_by = "adversarial_proposer"
        draft.reason = "deliberately wrong threshold must not promote"
        return draft

    rejected = governor.improve("demo-manual", _cases("v1"), wrong_threshold)
    catalog.register(_ref("v2", "v1"), (0.8, -0.4))
    rechecked = governor.recheck_knowledge("affine.bias", "v2")

    def replan_for_v2(manual: ExecutionManual, _baseline) -> ExecutionManual:
        draft = copy.deepcopy(manual)
        for node in draft.nodes:
            contract = node.package.contract
            refs = tuple(
                _ref("v2", "v1") if item.knowledge_id == "affine.bias" else item
                for item in contract.knowledge_refs
            )
            node.package.contract = replace(
                contract, knowledge_refs=refs, version=str(int(contract.version) + 1)
            )
        draft.created_by = "model_proposer"
        draft.reason = "replace stale knowledge references and revalidate every case"
        return draft

    replanned = governor.improve("demo-manual", _cases("v2"), replan_for_v2)
    active = registry.get_active("demo-manual")
    final_runs = []
    for case in _cases("v2"):
        meeting = governor.run_active(
            f"final-{case.case_id}", "demo-manual", case.inputs, case.expectations
        )
        final_runs.append(meeting.to_dict())

    checks = {
        "planner_removed_noop": optimized.action == "promoted"
        and optimized.active_version == 2
        and optimized.baseline_evaluation.cost == 3.0
        and optimized.candidate_evaluation.cost == 2.0,
        "wrong_plan_evaluated_every_case_and_rejected": rejected.action == "rejected"
        and len(rejected.candidate_evaluation.case_results) == 3
        and sum("error" in case for case in rejected.candidate_evaluation.case_results) == 1
        and sum("result" in case for case in rejected.candidate_evaluation.case_results) == 2,
        "knowledge_change_requires_recheck": rechecked == ["demo-manual"],
        "model_replan_promoted": replanned.action == "promoted" and replanned.active_version == 4,
        "active_manual_is_dynamic_content": [node.node_id for node in active.nodes] == ["delta", "conclusion"]
        and active.knowledge_versions == {"affine.bias": "v2"},
        "all_final_tasks_match": all(
            run["final_value"] == case.expectations["conclusion"]["value"]
            for run, case in zip(final_runs, _cases("v2"), strict=True)
        ),
    }
    document = {
        "schema": "dihong.dynamic-manual.v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "planner_boundary": "NativeManualPlanner is a deterministic proposer; arbitrary model proposers use the same governor contract.",
        "cost_semantics": "mean logical operator calls per task case; no wall-clock speed claim",
        "optimized_decision": optimized.to_dict(),
        "rejected_decision": rejected.to_dict(),
        "rechecked_manuals": rechecked,
        "replanned_decision": replanned.to_dict(),
        "active_manual": active.to_dict(),
        "final_runs": final_runs,
        "checks": checks,
    }
    (output_path / "result.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "status": document["status"],
        "active_version": active.version,
        "active_nodes": [node.node_id for node in active.nodes],
        "checks": checks,
        "output": str(output_path / "result.json"),
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]
    print(json.dumps(run_manual_demo(project_root / "artifacts" / "manual_demo"), ensure_ascii=False, indent=2))
