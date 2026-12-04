from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dihong.contracts import (
    AgendaNode,
    ExpertContext,
    ExpertContract,
    ExpertResult,
    KnowledgeRef,
)
from dihong.demo import create_runtime, make_agenda, run_short_meeting
from dihong.experts import Expert
from dihong.knowledge import (
    ClaimQuotaExceeded,
    KnowledgePool,
    KnowledgeSlice,
    KnowledgeUnavailable,
)
from dihong.meeting import AgendaError, EventLog, ExpertRegistry, MeetingRunner
from dihong.quality import QualityGateError
from dihong.storage import VersionedJsonWriter, WriteConflict, WriteOwnershipError


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "bootstrap.json"


class EmptyExpert(Expert):
    def run(self, inputs, context):
        return ExpertResult(
            expert_id=self.contract.expert_id,
            expert_version=self.contract.version,
            output_kind=self.contract.output_kind,
            value={},
            evidence=[],
            knowledge_usage=[],
            depends_on=(),
            metrics={},
        )


class DihongPrototypeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.work = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_short_meeting_runs_and_records_real_knowledge_use(self) -> None:
        runtime, result, delivery = run_short_meeting(CONFIG, [0.8, 0.2], self.work / "normal")
        self.assertEqual(result.order, ["check", "classify", "audit"])
        self.assertEqual(result.final_value["label"], "high")
        self.assertTrue(result.final_value["passed"])
        self.assertEqual(delivery["version"], 1)
        self.assertEqual(runtime.pool.load_count, 1)
        self.assertEqual(runtime.pool.hit_count, 0)
        usage = result.outputs["classify"].knowledge_usage
        self.assertEqual(len(usage), 1)
        self.assertFalse(usage[0]["ablated"])
        self.assertEqual(usage[0]["slice_id"], "demo_affine_classifier")
        self.assertEqual(usage[0]["version"], "1")
        for reports in result.gate_reports.values():
            for report in reports:
                self.assertTrue(report["passed"])
                self.assertGreater(report["checked_n"], 0)
        events = [json.loads(line) for line in (self.work / "normal" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[0]["event_type"], "meeting_started")
        self.assertEqual(events[-1]["event_type"], "meeting_completed")
        readback = json.loads((self.work / "normal" / "delivery.json").read_text(encoding="utf-8"))
        self.assertEqual(readback["payload"]["label"], "high")

    def test_unnamed_capability_is_not_gated_or_loaded(self) -> None:
        runtime = create_runtime(CONFIG, self.work / "short")
        agenda = [make_agenda([0.8, 0.2])[0]]
        result = runtime.runner.run("validate only", agenda, final_node="check")
        self.assertEqual(result.order, ["check"])
        self.assertEqual(runtime.registry.gate_calls, {"validate_numeric_features": 1})
        self.assertEqual(runtime.pool.load_count, 0)
        self.assertNotIn("classify_numeric_features", runtime.registry.gate_calls)
        self.assertNotIn("audit_prediction", runtime.registry.gate_calls)

    def test_counterfactual_ablation_changes_logits_and_is_rejected(self) -> None:
        runtime = create_runtime(CONFIG, self.work / "ablation", allow_ablation=True)
        expert = runtime.registry._by_id["shared_affine_classifier"]
        normal = expert.run({"features": [0.8, 0.2]}, ExpertContext("normal", "classify", 1))
        ablated = expert.run({"features": [0.8, 0.2]}, ExpertContext("ablated", "classify", 1, ablate=True))
        self.assertNotEqual(normal.value["logits"], ablated.value["logits"])
        self.assertEqual(ablated.value["logits"], [0.0, 0.0, 0.0])
        self.assertTrue(ablated.knowledge_usage[0]["ablated"])
        with self.assertRaises(QualityGateError) as caught:
            runtime.runner.run("ablation must not ship", make_agenda([0.8, 0.2]), ablate=True)
        reports = caught.exception.reports
        knowledge_report = next(item for item in reports if item["gate_what"] == "knowledge_parameter_participation")
        self.assertFalse(knowledge_report["passed"])

    def test_unknown_or_superseded_knowledge_is_rejected(self) -> None:
        pool = KnowledgePool()
        with self.assertRaises(KnowledgeUnavailable):
            pool.activate(KnowledgeRef("missing", "1"), "meeting", "expert")
        pool.register(KnowledgeSlice("old", "1", {"weight": [1.0]}, status="superseded"))
        with self.assertRaises(KnowledgeUnavailable):
            pool.activate(KnowledgeRef("old", "1"), "meeting", "expert")
        pool.register(KnowledgeSlice("model", "1", {"weight": [1.0]}))
        pool.register(KnowledgeSlice("model", "2", {"weight": [2.0]}, supersedes=("1",)))
        with self.assertRaises(KnowledgeUnavailable):
            pool.activate(KnowledgeRef("model", "1"), "meeting", "expert")

    def test_empty_quality_gate_cannot_pass(self) -> None:
        registry = ExpertRegistry()
        registry.register(EmptyExpert(ExpertContract(
            expert_id="empty",
            capability="empty",
            version="1",
            input_kind="none",
            output_kind="conclusion",
            output_target="state.empty",
        )))
        runner = MeetingRunner(registry, EventLog())
        with self.assertRaises(QualityGateError) as caught:
            runner.run("empty output", [AgendaNode("empty", "empty")])
        self.assertEqual(caught.exception.reports[0]["checked_n"], 0)
        self.assertFalse(caught.exception.reports[0]["passed"])

    def test_dependency_cycle_is_rejected(self) -> None:
        runner = MeetingRunner(ExpertRegistry(), EventLog())
        nodes = [
            AgendaNode("a", "unused", depends_on=("b",)),
            AgendaNode("b", "unused", depends_on=("a",)),
        ]
        with self.assertRaises(AgendaError):
            runner.run("cycle", nodes)

    def test_cascade_invalidation_marks_all_executed_descendants(self) -> None:
        _, result, _ = run_short_meeting(CONFIG, [0.8, 0.2], self.work / "cascade")
        invalidated = result.invalidate("classify", "test: upstream knowledge was rejected")
        self.assertEqual(set(invalidated), {"classify", "audit"})
        self.assertEqual(result.outputs["check"].status, "active")
        self.assertEqual(result.outputs["classify"].status, "superseded")
        self.assertEqual(result.outputs["audit"].status, "superseded")
        with self.assertRaises(AgendaError):
            result.assert_active("audit")
        events = [event for event in result.event_log.events if event["event_type"] == "cascade_invalidate"]
        self.assertEqual(len(events), 2)

    def test_shared_slice_reuses_one_object_and_claims_release(self) -> None:
        pool = KnowledgePool(per_expert_claim_parameters=10)
        pool.register(KnowledgeSlice("shared", "1", {"weight": [1.0, 2.0]}))
        with pool.activate(KnowledgeRef("shared", "1"), "m1", "e1") as first:
            first.mark_used()
            first_id = id(first.parameters)
            with pool.activate(KnowledgeRef("shared", "1"), "m2", "e2") as second:
                self.assertEqual(id(second.parameters), first_id)
                self.assertEqual(pool.load_count, 1)
                self.assertEqual(pool.hit_count, 1)
                self.assertEqual(pool.snapshot()[0]["leases"], 2)
                self.assertEqual(pool.snapshot()[0]["claimants"], 2)
        snapshot = pool.snapshot()[0]
        self.assertEqual(snapshot["leases"], 0)
        self.assertEqual(snapshot["claimants"], 0)
        self.assertTrue(snapshot["ever_used"])

    def test_nested_lease_releases_claim_only_after_last_exit(self) -> None:
        pool = KnowledgePool(per_expert_claim_parameters=10)
        pool.register(KnowledgeSlice("shared", "1", {"weight": [1.0]}))
        outer = pool.activate(KnowledgeRef("shared", "1"), "m", "expert")
        inner = pool.activate(KnowledgeRef("shared", "1"), "m", "expert")
        inner.__exit__(None, None, None)
        self.assertEqual(pool.snapshot()[0]["claimants"], 1)
        self.assertEqual(pool.snapshot()[0]["leases"], 1)
        outer.__exit__(None, None, None)
        self.assertEqual(pool.snapshot()[0]["claimants"], 0)
        self.assertEqual(pool.snapshot()[0]["leases"], 0)

    def test_full_pool_evicts_never_used_before_oldest_used_even_if_claimed(self) -> None:
        pool = KnowledgePool(active_budget_bytes=16, per_expert_claim_parameters=100)
        for name in ("a", "b", "c"):
            pool.register(KnowledgeSlice(name, "1", {"weight": [1.0]}))
        with pool.activate(KnowledgeRef("a", "1"), "m", "claimer"):
            pass
        with pool.activate(KnowledgeRef("b", "1"), "m", "user") as lease:
            lease.mark_used()
        with pool.activate(KnowledgeRef("c", "1"), "m", "newcomer"):
            pass
        self.assertFalse(pool.is_active("a", "1"))
        self.assertTrue(pool.is_active("b", "1"))
        self.assertTrue(pool.is_active("c", "1"))
        self.assertEqual(pool.eviction_count, 1)

    def test_claim_quota_does_not_create_private_copies(self) -> None:
        pool = KnowledgePool(per_expert_claim_parameters=1)
        pool.register(KnowledgeSlice("a", "1", {"weight": [1.0]}))
        pool.register(KnowledgeSlice("b", "1", {"weight": [2.0]}))
        with pool.activate(KnowledgeRef("a", "1"), "m", "expert"):
            with self.assertRaises(ClaimQuotaExceeded):
                pool.activate(KnowledgeRef("b", "1"), "m", "expert")
        self.assertEqual(pool.active_raw_bytes, 16)

    def test_single_writer_rejects_wrong_owner_and_stale_base_version(self) -> None:
        path = self.work / "delivery.json"
        writer = VersionedJsonWriter(path, owner="delivery")
        with self.assertRaises(WriteOwnershipError):
            writer.commit("other", 0, {"value": 1})
        first = writer.commit("delivery", 0, {"value": 1})
        self.assertEqual(first["version"], 1)
        with self.assertRaises(WriteConflict):
            writer.commit("delivery", 0, {"value": 2})
        second = writer.commit("delivery", 1, {"value": 2})
        self.assertEqual(second["version"], 2)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["payload"]["value"], 2)


if __name__ == "__main__":
    unittest.main()
