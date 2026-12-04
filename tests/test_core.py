from __future__ import annotations

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dihong.core.contracts import (
    MAX_KNOWLEDGE_PARAMETERS,
    MAX_PACKAGE_PARAMETERS,
    ContractError,
    KnowledgeApplicabilityError,
    KnowledgeCatalog,
    KnowledgeRef,
    KnowledgeVersionError,
    Package,
    PackageContract,
)
from dihong.core.demo import run_core_demo
from dihong.core.meeting import (
    AgendaNode,
    QualityGateError,
    ShortMeeting,
    VersionedStore,
    WriteVersionError,
)
from dihong.core.operators import PackageExecutor
from dihong.core.quality import evaluate_quality, quality_passed
from verify_core_artifact import verify_document


def knowledge_ref(version: str = "v1", supersedes: str = "") -> KnowledgeRef:
    return KnowledgeRef("affine.bias", version, "demo", supersedes=supersedes)


def neural_package(version: str = "v1") -> Package:
    ref = knowledge_ref(version)
    return Package(
        PackageContract(
            package_id="delta",
            version="1",
            operator="affine_delta",
            output_kind="delta",
            output_target="hidden",
            combine="weighted_residual",
            position="hidden.residual",
            weight_by="router.demo",
            knowledge_refs=(ref,),
            quality_gates=("non_empty", "finite_numeric", "knowledge_version", "task_oracle", "depth_honored"),
            compute_owner="neural",
            agenda_owner="host",
        ),
        parameters={"weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0)},
    )


def conclusion_package(depends_on: tuple[str, ...] = ("delta",)) -> Package:
    return Package(
        PackageContract(
            package_id="conclusion",
            version="1",
            operator="threshold_conclusion",
            output_kind="conclusion",
            output_target="answer",
            combine="candidate_only",
            depends_on=depends_on,
            quality_gates=("non_empty", "finite_numeric", "task_oracle", "depth_honored"),
            compute_owner="semantic",
            agenda_owner="host",
        ),
        parameters={"threshold": 0.5},
    )


def ready_catalog() -> KnowledgeCatalog:
    catalog = KnowledgeCatalog()
    catalog.register(knowledge_ref(), (0.5, -0.25))
    return catalog


class CoreContractTests(unittest.TestCase):
    def test_structured_output_cannot_be_disguised_as_neural_delta(self) -> None:
        with self.assertRaises(ContractError):
            PackageContract(
                package_id="bad",
                version="1",
                operator="threshold_conclusion",
                output_kind="conclusion",
                output_target="answer",
                combine="weighted_residual",
            )
        package = conclusion_package()
        self.assertEqual(package.contract.output_kind, "conclusion")
        self.assertEqual(package.contract.combine, "candidate_only")

    def test_knowledge_version_and_applicability_are_hard_gates(self) -> None:
        catalog = ready_catalog()
        activation = catalog.activate(knowledge_ref(), {"domain": "demo"}, step=1)
        self.assertEqual(activation.parameters, (0.5, -0.25))
        with self.assertRaises(KnowledgeApplicabilityError):
            catalog.activate(knowledge_ref(), {"domain": "other"}, step=1)
        catalog.register(knowledge_ref("v2", "v1"), (0.8, -0.4))
        with self.assertRaises(KnowledgeVersionError):
            catalog.activate(knowledge_ref(), {"domain": "demo"}, step=2)
        self.assertEqual(catalog.current_version("affine.bias"), "v2")

    def test_neural_and_structured_operators_execute_with_different_semantics(self) -> None:
        catalog = ready_catalog()
        neural = neural_package()
        activation = catalog.activate(knowledge_ref(), {"domain": "demo"}, step=1)
        delta = PackageExecutor().execute(
            neural, {"vector": (1.0, -1.0), "domain": "demo"}, (activation,), router_weight=1.0
        )
        self.assertEqual(delta.value, (0.5, -0.25))
        self.assertEqual(delta.state, (1.5, -1.25))
        structured = PackageExecutor().execute(conclusion_package(), {"score": 1.5, "domain": "demo"}, ())
        self.assertEqual(structured.value, {"label": "high", "score": 1.5})
        self.assertIsNone(structured.state)

    def test_empty_or_wrong_results_cannot_pass_quality(self) -> None:
        catalog = ready_catalog()
        activation = catalog.activate(knowledge_ref(), {"domain": "demo"}, step=1)
        result = PackageExecutor().execute(
            neural_package(), {"vector": (1.0, -1.0), "domain": "demo"}, (activation,)
        )
        good = evaluate_quality(
            neural_package().contract,
            result,
            expected={"value": (0.5, -0.25), "state": (1.5, -1.25)},
        )
        self.assertTrue(quality_passed(good))
        self.assertTrue(all(report.checked_n > 0 for report in good))
        wrong = PackageExecutor().execute(
            conclusion_package(), {"score": -1.0, "domain": "demo"}, ()
        )
        reports = evaluate_quality(
            conclusion_package().contract,
            wrong,
            expected={"value": {"label": "high", "score": 1.5}},
        )
        self.assertFalse(quality_passed(reports))
        oracle = next(report for report in reports if report.gate_what == "task_oracle")
        self.assertFalse(oracle.passed)
        self.assertEqual(oracle.checked_n, 1)

    def test_short_meeting_uses_dependencies_not_declaration_order(self) -> None:
        nodes = [
            AgendaNode(
                "conclusion",
                conclusion_package(),
                {"score": {"$from": "delta", "path": "state.0"}, "domain": "demo"},
                expected={"value": {"label": "high", "score": 1.5}},
            ),
            AgendaNode(
                "delta",
                neural_package(),
                {"vector": (1.0, -1.0), "domain": "demo"},
                expected={"value": (0.5, -0.25), "state": (1.5, -1.25)},
            ),
        ]
        result = ShortMeeting(ready_catalog()).run("short-1", nodes)
        self.assertEqual(result.order, ["delta", "conclusion"])
        self.assertEqual(result.final_value, {"label": "high", "score": 1.5})
        self.assertTrue(all(quality_passed(reports) for reports in result.quality.values()))
        self.assertTrue(any(event["event_type"] == "meeting_started" and event["payload"]["short"] == 1 for event in result.events))

    def test_invalid_agenda_and_failed_quality_do_not_deliver(self) -> None:
        cyclic = [
            AgendaNode("a", neural_package(), {}, depends_on=("b",), expected={}),
            AgendaNode("b", neural_package(), {}, depends_on=("a",), expected={}),
        ]
        cyclic[0].package.contract = replace(cyclic[0].package.contract, depends_on=("b",))
        cyclic[1].package.contract = replace(cyclic[1].package.contract, depends_on=("a",))
        with self.assertRaises(ContractError):
            ShortMeeting(ready_catalog()).run("cycle", cyclic)
        bad_node = AgendaNode(
            "conclusion",
            conclusion_package(depends_on=()),
            {"score": -1.0, "domain": "demo"},
            expected={"value": {"label": "high", "score": 1.5}},
        )
        with self.assertRaises(QualityGateError):
            ShortMeeting(ready_catalog()).run("bad-quality", [bad_node])

    def test_invalidation_and_knowledge_recheck_cover_all_descendants(self) -> None:
        nodes = [
            AgendaNode(
                "delta",
                neural_package(),
                {"vector": (1.0, -1.0), "domain": "demo"},
                expected={"value": (0.5, -0.25), "state": (1.5, -1.25)},
            ),
            AgendaNode(
                "conclusion",
                conclusion_package(),
                {"score": {"$from": "delta", "path": "state.0"}, "domain": "demo"},
                expected={"value": {"label": "high", "score": 1.5}},
            ),
        ]
        catalog = ready_catalog()
        result = ShortMeeting(catalog).run("recheck", nodes)
        catalog.register(knowledge_ref("v2", "v1"), (0.8, -0.4))
        invalidated = result.recheck_knowledge("affine.bias", "v2")
        self.assertEqual(invalidated, ["delta", "conclusion"])
        self.assertTrue(all(output.status == "needs_recheck" for output in result.outputs.values()))
        with self.assertRaises(ContractError):
            result.assert_active("delta")

    def test_single_writer_and_base_version_leave_no_partial_write(self) -> None:
        store = VersionedStore("delivery")
        store.commit("delivery", "answer", {"label": "high"}, base_version=0)
        with self.assertRaises(WriteVersionError):
            store.commit("other", "answer", {"label": "low"}, base_version=1)
        with self.assertRaises(WriteVersionError):
            store.commit("delivery", "answer", {"label": "low"}, base_version=0)
        self.assertEqual(store.read("answer"), {"label": "high"})
        self.assertEqual(store.version("answer"), 1)

    def test_actual_parameter_budgets_and_unsupported_modes(self) -> None:
        package = neural_package()
        self.assertEqual(package.parameter_count, 6)
        self.assertEqual(MAX_PACKAGE_PARAMETERS, 4_000_000)
        self.assertEqual(MAX_KNOWLEDGE_PARAMETERS, 1_000_000)
        package.contract = replace(package.contract, async_mode="async")
        with self.assertRaises(ContractError):
            PackageExecutor().execute(package, {"vector": (1.0, -1.0), "domain": "demo"}, ())

    def test_empty_outputs_and_persistent_write_failures_have_no_false_success(self) -> None:
        catalog = ready_catalog()
        activation = catalog.activate(knowledge_ref(), {"domain": "demo"}, step=1)
        result = PackageExecutor().execute(
            neural_package(), {"vector": (1.0, -1.0), "domain": "demo"}, (activation,)
        )
        empty = replace(result, value=(), state=None)
        reports = evaluate_quality(
            neural_package().contract,
            empty,
            expected={"value": (0.5, -0.25), "state": (1.5, -1.25)},
        )
        self.assertFalse(quality_passed(reports))
        self.assertEqual(next(r for r in reports if r.gate_what == "non_empty").checked_n, 0)
        self.assertEqual(next(r for r in reports if r.gate_what == "finite_numeric").checked_n, 0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "store.json"
            store = VersionedStore("delivery", path)
            store.commit("delivery", "answer", {"label": "high"}, base_version=0)
            before = path.read_bytes()
            with self.assertRaises(WriteVersionError):
                store.commit("delivery", "answer", {"label": "low"}, base_version=0)
            with self.assertRaises(WriteVersionError):
                store.commit("other", "answer", {"label": "low"}, base_version=1)
            self.assertEqual(path.read_bytes(), before)
            reloaded = VersionedStore("delivery", path)
            self.assertEqual(reloaded.read("answer"), {"label": "high"})
            self.assertEqual(reloaded.version("answer"), 1)

    def test_short_meeting_commits_through_the_real_write_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "meeting-store.json"
            store = VersionedStore("delivery", path)
            package = conclusion_package(depends_on=())
            package.contract = replace(
                package.contract, writes="W", write_scope="answer", agenda_owner="delivery"
            )
            node = AgendaNode(
                "conclusion",
                package,
                {"score": 1.5, "domain": "demo"},
                expected={"value": {"label": "high", "score": 1.5}},
            )
            ShortMeeting(ready_catalog(), store=store).run("write-meeting", [node])
            self.assertEqual(store.read("answer"), {"label": "high", "score": 1.5})
            before = path.read_bytes()
            with self.assertRaises(WriteVersionError):
                ShortMeeting(ready_catalog(), store=store).run("stale-write-meeting", [node])
            self.assertEqual(path.read_bytes(), before)

    def test_public_core_demo_writes_versioned_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            summary = run_core_demo(output)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["order"], ["delta", "conclusion"])
            self.assertEqual(summary["recheck_nodes"], ["delta", "conclusion"])
            document = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(document["final_value"]["label"], "high")
            self.assertTrue(document["checks"]["all_quality_checks_nonempty"])
            self.assertTrue(document["checks"]["knowledge_v1_evidence_present"])
            self.assertTrue(all(item["status"] == "needs_recheck" for item in document["outputs"].values()))
            self.assertTrue(all(verify_document(document).values()))


if __name__ == "__main__":
    unittest.main()
