from __future__ import annotations

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dihong.core.contracts import KnowledgeCatalog, KnowledgeRef, Package, PackageContract
from dihong.core.manual import (
    ExecutionManual,
    ManualError,
    ManualGovernor,
    ManualRegistry,
    ManualValidator,
    NativeManualPlanner,
    PromotionPolicy,
    ValidationCase,
)
from dihong.core.meeting import AgendaNode
from dihong.core.manual_demo import run_manual_demo
from verify_manual_artifact import adversarial_mutations_detected, verify_document


def ref(version: str = "v1", supersedes: str = "") -> KnowledgeRef:
    return KnowledgeRef("affine.bias", version, "demo", supersedes=supersedes)


def make_manual(version: int = 1, include_noop: bool = True, threshold: float = 0.5) -> ExecutionManual:
    knowledge = ref()
    delta = Package(
        PackageContract(
            package_id="delta",
            version="1",
            operator="affine_delta",
            output_kind="delta",
            output_target="hidden",
            combine="weighted_residual",
            position="hidden.residual",
            weight_by="router.demo",
            knowledge_refs=(knowledge,),
            quality_gates=("non_empty", "finite_numeric", "knowledge_version", "task_oracle", "depth_honored"),
            compute_owner="neural",
            agenda_owner="host",
        ),
        {"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )
    noop = Package(
        PackageContract(
            package_id="noop",
            version="1",
            operator="affine_delta",
            output_kind="delta",
            output_target="hidden",
            combine="weighted_residual",
            position="hidden.residual",
            weight_by="router.demo",
            depends_on=("delta",),
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="neural",
            agenda_owner="host",
        ),
        {"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )
    conclusion = Package(
        PackageContract(
            package_id="conclusion",
            version="1",
            operator="threshold_conclusion",
            output_kind="conclusion",
            output_target="answer",
            combine="candidate_only",
            depends_on=("noop" if include_noop else "delta",),
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="semantic",
            agenda_owner="host",
            online_mutable=("threshold",),
        ),
        {"threshold": threshold},
    )
    nodes = [
        AgendaNode(
            "delta",
            delta,
            {"vector": {"$input": "vector"}, "domain": {"$input": "domain"}},
        ),
        *(
            [
                AgendaNode(
                    "noop",
                    noop,
                    {"vector": {"$from": "delta", "path": "state"}, "domain": {"$input": "domain"}},
                )
            ]
            if include_noop
            else []
        ),
        AgendaNode(
            "conclusion",
            conclusion,
            {
                "score": {"$from": "noop" if include_noop else "delta", "path": "state.0"},
                "domain": {"$input": "domain"},
            },
        ),
    ]
    return ExecutionManual(
        manual_id="demo-manual",
        version=version,
        parent_version=version - 1,
        nodes=tuple(nodes),
        final_node="conclusion",
        created_by="test",
        reason="initial execution manual" if version == 1 else "candidate",
    )


def cases_for(version: str = "v1") -> tuple[ValidationCase, ...]:
    knowledge = {"v1": (0.5, -0.25), "v2": (0.8, -0.4)}[version]
    cases = []
    for case_id, vector in (("high", (1.0, -1.0)), ("low", (-2.0, 0.25)), ("boundary", (-0.5, 2.0))):
        delta = knowledge
        state = tuple(vector[index] + knowledge[index] for index in range(2))
        expectations = {
            "delta": {"value": delta, "state": state},
            "noop": {"value": (0.0, 0.0), "state": state},
            "conclusion": {
                "value": {"label": "high" if state[0] >= 0.5 else "low", "score": state[0]}
            },
        }
        cases.append(
            ValidationCase(
                case_id=case_id,
                inputs={"vector": vector, "domain": "demo"},
                expectations=expectations,
            )
        )
    return tuple(cases)


def ready_governor() -> tuple[KnowledgeCatalog, ManualRegistry, ManualGovernor]:
    catalog = KnowledgeCatalog()
    catalog.register(ref(), (0.5, -0.25))
    registry = ManualRegistry()
    registry.register_initial(make_manual())
    validator = ManualValidator(catalog)
    governor = ManualGovernor(registry, validator, PromotionPolicy(minimum_quality=1.0))
    return catalog, registry, governor


class DynamicManualTests(unittest.TestCase):
    def test_manual_is_a_reusable_template_not_a_fixed_task_payload(self) -> None:
        _, _, governor = ready_governor()
        case = cases_for()[0]
        result = governor.run_active("template-run", "demo-manual", case.inputs, case.expectations)
        self.assertEqual(result.final_value, {"label": "high", "score": 1.5})
        self.assertEqual(result.order, ["delta", "noop", "conclusion"])
        self.assertEqual(result.agenda_card_version, "demo-manual@1")

    def test_native_planner_removes_noop_and_promotes_only_after_validation(self) -> None:
        _, registry, governor = ready_governor()
        decision = governor.improve("demo-manual", cases_for(), NativeManualPlanner())
        self.assertEqual(decision.action, "promoted")
        self.assertEqual(decision.active_version, 2)
        active = registry.get_active("demo-manual")
        self.assertEqual([node.node_id for node in active.nodes], ["delta", "conclusion"])
        self.assertLess(decision.candidate_evaluation.cost, decision.baseline_evaluation.cost)
        self.assertEqual(decision.candidate_evaluation.quality, decision.baseline_evaluation.quality)
        for case in cases_for():
            result = governor.run_active("optimized-" + case.case_id, "demo-manual", case.inputs, case.expectations)
            self.assertEqual(result.order, ["delta", "conclusion"])
            self.assertEqual(result.final_value, case.expectations["conclusion"]["value"])

    def test_wrong_or_equal_plan_cannot_promote(self) -> None:
        _, registry, governor = ready_governor()
        governor.improve("demo-manual", cases_for(), NativeManualPlanner())

        def wrong_threshold(manual: ExecutionManual, _baseline) -> ExecutionManual:
            draft = copy.deepcopy(manual)
            for node in draft.nodes:
                if node.node_id == "conclusion":
                    node.package.parameters["threshold"] = 100.0
            draft.reason = "deliberately wrong adversarial proposal"
            return draft

        rejected = governor.improve("demo-manual", cases_for(), wrong_threshold)
        self.assertEqual(rejected.action, "rejected")
        self.assertEqual(registry.get_active("demo-manual").version, 2)
        self.assertEqual(registry.status("demo-manual", 3), "rejected")
        self.assertEqual(len(rejected.candidate_evaluation.case_results), 3)
        self.assertEqual(sum("error" in case for case in rejected.candidate_evaluation.case_results), 1)
        self.assertEqual(sum("result" in case for case in rejected.candidate_evaluation.case_results), 2)
        unchanged = governor.improve("demo-manual", cases_for(), lambda manual, _baseline: copy.deepcopy(manual))
        self.assertEqual(unchanged.action, "rejected")
        self.assertEqual(registry.get_active("demo-manual").version, 2)

    def test_knowledge_change_between_validation_and_promotion_is_rejected(self) -> None:
        catalog, registry, governor = ready_governor()
        active = registry.get_active("demo-manual")
        candidate = registry.submit(NativeManualPlanner()(active, None))
        baseline_evaluation = governor.validator.evaluate(active, cases_for())
        candidate_evaluation = governor.validator.evaluate(candidate, cases_for())
        catalog.register(ref("v2", "v1"), (0.8, -0.4))
        with self.assertRaises(ManualError):
            governor.promote(candidate, candidate_evaluation, baseline_evaluation)
        self.assertEqual(registry.current("demo-manual").version, 1)
        self.assertEqual(registry.status("demo-manual", 2), "rejected")

    def test_knowledge_recheck_requires_model_to_replan(self) -> None:
        catalog, registry, governor = ready_governor()
        governor.improve("demo-manual", cases_for(), NativeManualPlanner())
        catalog.register(ref("v2", "v1"), (0.8, -0.4))
        self.assertEqual(governor.recheck_knowledge("affine.bias", "v2"), ["demo-manual"])
        with self.assertRaises(ManualError):
            registry.get_active("demo-manual")

        def update_knowledge(manual: ExecutionManual, _baseline) -> ExecutionManual:
            draft = copy.deepcopy(manual)
            for node in draft.nodes:
                contract = node.package.contract
                refs = tuple(ref("v2", "v1") if item.knowledge_id == "affine.bias" else item for item in contract.knowledge_refs)
                node.package.contract = replace(contract, knowledge_refs=refs, version=str(int(contract.version) + 1))
            draft.reason = "knowledge v2 requires manual revalidation"
            return draft

        decision = governor.improve("demo-manual", cases_for("v2"), update_knowledge)
        self.assertEqual(decision.action, "promoted")
        self.assertEqual(decision.active_version, 3)
        result = governor.run_active(
            "knowledge-v2", "demo-manual", cases_for("v2")[0].inputs, cases_for("v2")[0].expectations
        )
        self.assertEqual(result.final_value, {"label": "high", "score": 1.8})

    def test_rollback_creates_a_new_revalidated_version(self) -> None:
        _, registry, governor = ready_governor()
        governor.improve("demo-manual", cases_for(), NativeManualPlanner())
        original_signature = registry.get("demo-manual", 1).signature
        decision = governor.rollback("demo-manual", 1, cases_for())
        self.assertEqual(decision.action, "rolled_back")
        self.assertEqual(decision.active_version, 3)
        self.assertEqual(registry.get_active("demo-manual").signature, original_signature)
        self.assertEqual(registry.status("demo-manual", 1), "superseded")

    def test_online_plan_cannot_change_expert_weights(self) -> None:
        _, registry, governor = ready_governor()

        def change_weights(manual: ExecutionManual, _baseline) -> ExecutionManual:
            draft = copy.deepcopy(manual)
            for node in draft.nodes:
                if node.node_id == "delta":
                    node.package.parameters["weights"] = (1.0, 0.0, 0.0, 1.0)
            return draft

        with self.assertRaisesRegex(ManualError, "cannot change expert"):
            governor.improve("demo-manual", cases_for(), change_weights)
        self.assertEqual(registry.current("demo-manual").version, 1)

    def test_public_dynamic_manual_demo_is_independently_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            summary = run_manual_demo(Path(temporary))
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["active_version"], 4)
            self.assertEqual(summary["active_nodes"], ["delta", "conclusion"])
            document = json.loads((Path(temporary) / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(all(verify_document(document).values()))
            self.assertTrue(adversarial_mutations_detected(document))


if __name__ == "__main__":
    unittest.main()
