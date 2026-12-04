from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dihong.core.contracts import Package
from dihong.core.general_operators import NativeOperatorExecutor
from dihong.core.manual import ExecutionManual
from dihong.core.meeting import AgendaNode
from dihong.core.resources import MultiMeetingScheduler, ResourceLedger
from dihong.core.runtime import (
    MeetingRuntime,
    OwnershipLedger,
    ResidencyManager,
    RuntimeStateError,
    TraceSegment,
    WorldState,
)
from test_manual import cases_for, make_manual, ready_governor


def delta_package(**changes):
    node = make_manual().nodes[0]
    contract = replace(node.package.contract, knowledge_refs=(), **changes)
    return Package(contract, dict(node.package.parameters))


class GeneralOperatorTests(unittest.TestCase):
    def test_dynamic_depth_executes_requested_iterations(self) -> None:
        package = delta_package(depth=2)
        result = NativeOperatorExecutor().execute(package, {"vector": (1.0, -1.0)}, (), 1.0)
        self.assertEqual(result.state, (1.0, -1.0))
        self.assertEqual(result.metrics["depth"], 2)
        nonzero = delta_package(depth=2, weight_by="constant")
        nonzero.parameters["weights"] = (1.0, 0.0, 0.0, 1.0)
        nonzero.parameters["bias"] = (0.5, 0.25)
        result = NativeOperatorExecutor().execute(nonzero, {"vector": (1.0, -1.0)}, (), 0.0)
        self.assertEqual(result.state, (5.5, -3.25))

    def test_combine_modes_and_append_have_distinct_state(self) -> None:
        package = delta_package(weight_by="constant")
        package.parameters["weights"] = (1.0, 0.0, 0.0, 1.0)
        executor = NativeOperatorExecutor()
        residual = executor.execute(package, {"vector": (1.0, 2.0)}, ())
        replaced = executor.execute(delta_package(
            combine="replace", weight_by="constant"
        ), {"vector": (1.0, 2.0)}, ())
        candidate = executor.execute(delta_package(
            combine="candidate_only", weight_by="constant"
        ), {"vector": (1.0, 2.0)}, ())
        appended = executor.execute(delta_package(
            combine="append", weight_by="constant"
        ), {"vector": (1.0, 2.0)}, ())
        self.assertEqual(residual.state, (2.0, 4.0))
        self.assertEqual(replaced.state, (0.0, 0.0))
        self.assertEqual(candidate.state, (1.0, 2.0))
        self.assertEqual(appended.state, (1.0, 2.0, 0.0, 0.0))

    def test_token_dispatch_and_stream_clock_execute_each_token(self) -> None:
        package = delta_package(dispatch="token", time="stream", weight_by="constant")
        result = NativeOperatorExecutor().execute(
            package, {"vector": ((1.0, 2.0), (3.0, 4.0)), "stream_index": 0}, ()
        )
        self.assertEqual(len(result.state), 2)
        self.assertEqual(result.metrics["tokens"], 2)
        self.assertEqual(result.metrics["dispatch"], "token")

    def test_valid_when_capacity_and_time_are_real_gates(self) -> None:
        package = delta_package(valid_when=("risk<=0.5",), time="step")
        executor = NativeOperatorExecutor()
        with self.assertRaises(Exception):
            executor.execute(package, {"vector": (1.0, 2.0), "risk": 0.2}, ())
        accepted = executor.execute(package, {"vector": (1.0, 2.0), "risk": 0.2, "step": 3}, ())
        self.assertEqual(accepted.metrics["step"], 3)
        rejected = delta_package(capacity="reject")
        with self.assertRaises(Exception):
            executor.execute(rejected, {"vector": (1.0, 2.0), "_capacity_remaining": 0}, ())
        with self.assertRaises(Exception):
            executor.execute(delta_package(valid_when=("__import__('os')",)), {"vector": (1.0, 2.0)}, ())

    def test_seeded_randomness_is_replayable(self) -> None:
        package = delta_package(rng="seeded", weight_by="router")
        package.parameters["weights"] = (1.0, 0.0, 0.0, 1.0)
        executor = NativeOperatorExecutor()
        first = executor.execute(package, {"vector": (1.0, 2.0), "_seed": 7}, ())
        second = executor.execute(package, {"vector": (1.0, 2.0), "_seed": 7}, ())
        self.assertEqual(first.state, second.state)
        self.assertEqual(first.metrics["seed"], 7)


class RuntimeTests(unittest.TestCase):
    def test_dynamic_append_executes_only_new_node(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("dynamic", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        runtime.run_ready(session)
        original = make_manual(include_noop=False).nodes[-1]
        extra = AgendaNode(
            "second-check",
            Package(replace(
                original.package.contract, package_id="second-check", depends_on=("conclusion",),
            ), dict(original.package.parameters)),
            {"score": {"$from": "conclusion", "path": "value.score"}, "domain": {"$input": "domain"}},
            expected={"value": case.expectations["conclusion"]["value"]},
        )
        runtime.append_node(session, extra, final=True)
        runtime.run_ready(session)
        self.assertEqual(session.execution_counts, {"delta": 1, "noop": 1, "conclusion": 1, "second-check": 1})
        self.assertEqual(session.final_node, "second-check")

    def test_external_wait_resume_preserves_results_and_does_not_replay(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("resume", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        runtime.run_ready(session)
        original = make_manual(include_noop=False).nodes[-1]
        extra = AgendaNode(
            "external-check",
            Package(replace(
                original.package.contract, package_id="external-check", depends_on=("conclusion",),
            ), dict(original.package.parameters)),
            {"score": {"$input": "latest_receipt.score"}, "domain": {"$input": "domain"}},
        )
        runtime.append_node(session, extra, final=True)
        ticket = runtime.wait_external(session, {"tool": "numeric-oracle"})
        runtime.resume(session, ticket, {"score": 1.8})
        session.expectations["external-check"] = {"value": {"label": "high", "score": 1.8}}
        runtime.run_ready(session)
        self.assertEqual(session.execution_counts["delta"], 1)
        self.assertEqual(session.execution_counts["external-check"], 1)
        self.assertEqual(session.receipts[ticket], {"score": 1.8})

    def test_trace_cleanup_requires_sealed_and_no_cross_reference(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("trace", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        session.segments["sealed-free"] = TraceSegment("sealed-free", 0, 0, sealed=True)
        session.segments["sealed-ref"] = TraceSegment("sealed-ref", 0, 0, sealed=True, cross_references=1)
        results = runtime.clean_traces(session)
        self.assertEqual(results["segment-0"], "retained")
        self.assertEqual(results["sealed-free"], "released")
        self.assertEqual(results["sealed-ref"], "retained")

    def test_incremental_input_uses_lcp_and_marks_suffix(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start(
            "stream-in", make_manual(), task_inputs=case.inputs, expectations=case.expectations,
            input_chunks=("a", "b", "c"),
        )
        runtime.run_ready(session)
        session.segments["prefix"] = TraceSegment("prefix", 0, 1, sealed=True)
        result = runtime.incremental_input(session, ("a", "changed", "c"))
        self.assertEqual(result["lcp"], 1)
        self.assertNotIn("prefix", result["invalidated_segments"])
        self.assertIn("segment-0", result["invalidated_segments"])
        self.assertEqual(set(result["invalidated_nodes"]), {"delta", "noop", "conclusion"})

    def test_negative_cascade_recomputes_all_descendants(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("negative", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        runtime.run_ready(session)
        changed = runtime.invalidate(session, "delta", "later evidence rejected delta")
        self.assertEqual(changed, ["delta", "noop", "conclusion"])
        runtime.run_ready(session)
        self.assertEqual(session.execution_counts, {"delta": 2, "noop": 2, "conclusion": 2})

    def test_stream_output_does_not_imply_expert_release(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("stream-out", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        chunks = list(runtime.stream_output(session, ("a", "b")))
        manager = ResidencyManager()
        resident = manager.register("stream-out", "e1", "meeting", "trace://stream-out")
        self.assertEqual(len(chunks), 2)
        self.assertTrue(resident.compute_resident)
        manager.end_agenda("stream-out", "e1", sealed=False, has_downstream=False)
        self.assertTrue(resident.compute_resident)

    def test_residency_wait_and_swap_boundaries(self) -> None:
        manager = ResidencyManager()
        item = manager.register("m", "e", "meeting", "trace://m/e")
        manager.waiting_external("m", "e")
        self.assertFalse(item.compute_resident)
        self.assertTrue(item.seat_reserved)
        with self.assertRaises(RuntimeStateError):
            manager.swap_out("m", "e", sealed=False)
        manager.swap_out("m", "e", sealed=True)
        self.assertEqual(item.state, "swapped")

    def test_world_rollout_has_checkpoint_rollback(self) -> None:
        world = WorldState((0.0, 1.0))
        world.rollout(lambda state: (state[0] + 1.0, state[1] * 2.0), 3)
        self.assertEqual(world.state, (3.0, 8.0))
        world.rollback(1)
        self.assertEqual(world.state, (1.0, 2.0))
        self.assertEqual(world.step, 1)


    def test_checkpoint_restores_live_wait_without_replaying_completed_nodes(self) -> None:
        catalog, _, _ = ready_governor()
        runtime = MeetingRuntime(catalog)
        case = cases_for()[0]
        session = runtime.start("checkpoint", make_manual(), task_inputs=case.inputs, expectations=case.expectations)
        runtime.run_ready(session)
        original = make_manual(include_noop=False).nodes[-1]
        extra = AgendaNode(
            "external-check",
            Package(replace(
                original.package.contract, package_id="external-check", depends_on=("conclusion",),
            ), dict(original.package.parameters)),
            {"score": {"$input": "latest_receipt.score"}, "domain": {"$input": "domain"}},
        )
        runtime.append_node(session, extra, final=True)
        session.expectations["external-check"] = {"value": {"label": "high", "score": 1.8}}
        ticket = runtime.wait_external(session, {"tool": "oracle"})
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = runtime.export_checkpoint(session, Path(temporary) / "meeting.json")
            restored_runtime = MeetingRuntime(catalog)
            restored = restored_runtime.import_checkpoint(checkpoint)
            restored_runtime.resume(restored, ticket, {"score": 1.8})
            restored_runtime.run_ready(restored)
            self.assertEqual(restored.execution_counts["delta"], 1)
            self.assertEqual(restored.execution_counts["noop"], 1)
            self.assertEqual(restored.execution_counts["conclusion"], 1)
            self.assertEqual(restored.execution_counts["external-check"], 1)
            document = json.loads(checkpoint.read_text(encoding="utf-8"))
            document["payload"]["execution_counts"]["delta"] = 2
            checkpoint.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeStateError, "hash mismatch"):
                restored_runtime.import_checkpoint(checkpoint)

    def test_ownership_transfer_checks_old_owner_basis_and_version(self) -> None:
        ledger = OwnershipLedger()
        record = ledger.register("answer", "host-a")
        with self.assertRaises(RuntimeStateError):
            ledger.transfer(
                "answer", old_owner="host-b", new_owner="host-c",
                basis="quality review", expected_version=0,
            )
        self.assertEqual((record.owner, record.version), ("host-a", 0))
        ledger.transfer(
            "answer", old_owner="host-a", new_owner="host-b",
            basis="handoff after segment seal", expected_version=0,
        )
        self.assertEqual((record.owner, record.version), ("host-b", 1))
        self.assertEqual(ledger.events[-1]["basis"], "handoff after segment seal")


class ResourceTests(unittest.TestCase):
    def test_multi_meeting_wait_frees_compute_but_retains_allocation(self) -> None:
        scheduler = MultiMeetingScheduler(max_compute_slots=1, max_resident_parameters=10)
        first = scheduler.register("m1", risk=1.0, resident_parameters=2)
        second = scheduler.register("m2", risk=0.5, resident_parameters=2)
        self.assertEqual(first.state, "active")
        self.assertEqual(second.state, "queued")
        scheduler.waiting_external("m1")
        self.assertEqual(second.state, "active")
        resumed = scheduler.resume("m1")
        self.assertEqual(resumed.state, "queued")
        scheduler.complete("m2")
        self.assertEqual(resumed.state, "active")
        self.assertEqual(scheduler.snapshot()["peak_compute_slots"], 1)

    def test_queued_meetings_do_not_consume_resident_budget_before_admission(self) -> None:
        scheduler = MultiMeetingScheduler(max_compute_slots=2, max_resident_parameters=10)
        scheduler.register("active", risk=1.0, resident_parameters=6)
        large = scheduler.register("large", risk=0.9, resident_parameters=8)
        small = scheduler.register("small", risk=0.1, resident_parameters=4)
        self.assertEqual(large.state, "queued")
        self.assertEqual(small.state, "active")
        self.assertEqual(scheduler.snapshot()["resident_parameters"], 10)
        scheduler.complete("active")
        self.assertEqual(large.state, "queued")
        scheduler.complete("small")
        self.assertEqual(large.state, "active")

    def test_resource_ledger_measures_and_leaves_gpu_unknown(self) -> None:
        ledger = ResourceLedger()
        with ledger.measure("tiny-forward", logical_operator_calls=2, expert_parameters=7, knowledge_unique_parameters=2):
            sum(index * index for index in range(20))
        summary = ledger.summary()
        self.assertEqual(summary["samples"], 1)
        self.assertGreaterEqual(summary["wall_ms"]["p50"], 0.0)
        self.assertEqual(summary["logical_operator_calls"], 2)
        self.assertIsNone(summary["gpu_bytes"])


if __name__ == "__main__":
    unittest.main()
