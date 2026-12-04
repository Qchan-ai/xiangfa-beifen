"""One small end-to-end artifact spanning the current native mechanisms."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from dihong.core.composition import (
    ExperienceSlice,
    KnowledgeEntry,
    KnowledgeLibrary,
    ParameterSlice,
)
from dihong.core.contracts import Package
from dihong.core.manual import ExecutionManual
from dihong.core.meeting import AgendaNode
from dihong.core.model import DihongModel
from dihong.core.persistence import PersistentManualRegistry
from dihong.core.planner import NativePlannerModel
from dihong.core.resources import MultiMeetingScheduler
from dihong.core.runtime import (
    MeetingRuntime, OwnershipLedger, RuntimeStateError, TraceSegment, WorldState,
)
from dihong.core.training import experience_gradient, planner_gradient
from dihong.core.manual_demo import _cases, _manual


FEATURES = ("zero_nodes", "stale_knowledge", "risk", "text_hash")
ACTIONS = NativePlannerModel.DEFAULT_ACTIONS


def _entry(entry_id: str, values: tuple[float, ...], domains: tuple[str, ...]) -> KnowledgeEntry:
    return KnowledgeEntry(
        entry_id, entry_id, "Complete semantic parameter entry for the native lightweight artifact",
        ParameterSlice(
            entry_id + ".tensor", "local-pretrained-parameters", "complete-vector",
            (len(values),), "float64", values, cap_target=1_000_000,
        ),
        domains,
    )


def _planner() -> NativePlannerModel:
    weights = [0.0] * (len(ACTIONS) * len(FEATURES))
    weights[ACTIONS.index("remove_zero") * len(FEATURES)] = 1.0
    experience = ExperienceSlice(
        "experience.planner", "native agenda planning", "local-pretrained-parameters",
        "complete-planner-matrix",
        {"weights": tuple(weights), "bias": (0.0,) * len(ACTIONS), "knowledge_gates": {}},
    )
    return NativePlannerModel(experience, feature_names=FEATURES, actions=ACTIONS)


def verify_document(document: dict[str, Any]) -> dict[str, bool]:
    direct = document["direct_expert"]
    expected_state = tuple(
        direct["vector"][index]
        + direct["gate"] * direct["knowledge_values"][index]
        for index in range(len(direct["vector"]))
    )
    meeting = document["dynamic_meeting"]
    replay = document["external_resume"]
    persistence = document["persistence"]
    world = document["world"]
    scheduler = document["scheduler"]
    pool = document["pool"]
    resource = document["resources"]
    return {
        "direct_math_recomputed": direct["state"] == list(expected_state),
        "direct_and_meeting_match": meeting["state"] == direct["state"],
        "planner_removed_only_zero_node": document["planning"]["active_nodes"] == ["delta", "conclusion"]
        and document["planning"]["action"] == "promoted",
        "external_resume_did_not_replay_prefix": replay["before"]["delta"] == 1
        and replay["after"]["delta"] == 1
        and replay["after"]["conclusion"] == 1
        and replay["after"]["external-check"] == 1,
        "checkpoint_restores_live_state": document["checkpoint"]["restored_state"] == "waiting_external"
        and document["checkpoint"]["completed_counts_preserved"] is True
        and len(document["checkpoint"]["sha256"]) == 64,
        "primary_claim_and_budget_recorded": document["claims"]["primary"] == ["direct", "experience.demo"]
        and document["claims"]["claimed_parameters"] == 2,
        "ownership_transfer_and_stale_rejection": document["ownership"] == {
            "owner": "host-b", "version": 1, "stale_transfer_rejected": True
        },
        "persistent_pointer_and_signature_reloaded": persistence["active_version"] == 2
        and persistence["signature_match"] is True,
        "pool_shared_one_copy": pool["loads"] == 1 and pool["hits"] == 2
        and pool["resident_parameters"] == 2,
        "trace_lifetimes_respected": document["trace_cleanup"] == {
            "segment-0": "retained", "sealed-free": "released", "sealed-ref": "retained"
        },
        "incremental_lcp_is_suffix_only": document["incremental"]["lcp"] == 1
        and set(document["incremental"]["invalidated_nodes"]) == {"delta", "conclusion"},
        "world_rollback_exact": world["after_rollout"] == [3.0, 8.0]
        and world["after_rollback"] == [1.0, 2.0] and world["step"] == 1,
        "scheduler_never_exceeded_one_slot": scheduler["peak_compute_slots"] == 1
        and scheduler["final_m1_state"] == "active",
        "resource_measurements_are_real_and_scoped": resource["samples"] == 4
        and resource["wall_ms"]["p50"] >= 0.0
        and math.isfinite(resource["wall_ms"]["p99"])
        and resource["gpu_bytes"] is None,
        "gradient_did_not_mutate_parameters": document["gradients"]["planner_parameters_unchanged"] is True
        and document["gradients"]["experience_parameters_unchanged"] is True
        and document["gradients"]["training_executed"] is False,
        "no_external_model": document["snapshot"]["external_model"] is False,
    }


def adversarial_mutations_detected(document: dict[str, Any]) -> bool:
    mutations = []
    changed = copy.deepcopy(document)
    changed["direct_expert"]["state"][0] += 1.0
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["external_resume"]["after"]["delta"] = 2
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["pool"]["loads"] = 3
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["world"]["after_rollback"] = [0.0, 1.0]
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["resources"]["gpu_bytes"] = 0
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["persistence"]["active_version"] = 3
    mutations.append(changed)
    changed = copy.deepcopy(document)
    changed["checkpoint"]["completed_counts_preserved"] = False
    mutations.append(changed)
    return all(not all(verify_document(mutated).values()) for mutated in mutations)


def run_full_demo(output_directory: str | Path) -> dict[str, Any]:
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    library = KnowledgeLibrary()
    library.register(_entry("base", (0.0, 0.0), ("demo",)))
    library.register(_entry("affine.bias", (0.5, -0.25), ("demo",)))
    registry = PersistentManualRegistry(output / "manual_registry.json")
    registry.register_initial(_manual())
    model = DihongModel(
        library, _planner(), registry=registry, pool_capacity_parameters=100,
    )

    planning_decision = model.improve("demo-manual", _cases("v1"), task={})
    active = registry.get_active("demo-manual")
    direct_experience = ExperienceSlice(
        "experience.demo", "knowledge-weighted affine use", "local-pretrained-parameters",
        "complete-affine-matrix",
        {
            "weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0),
            "knowledge_gates": {"affine.bias": 1.0},
        },
    )
    model.register_experience(direct_experience)
    direct = model.forward_expert(
        direct_experience, ("affine.bias",), (1.0, -1.0), domain="demo", meeting_id="direct",
    )

    case = _cases("v1")[0]
    dynamic = model.start_meeting(
        "dynamic", active, task_inputs=case.inputs,
        expectations={key: case.expectations[key] for key in ("delta", "conclusion")},
        input_chunks=("a", "b", "c"),
    )
    model.run_meeting(dynamic)
    source = active.nodes[-1]
    external = AgendaNode(
        "external-check",
        Package(replace(
            source.package.contract, package_id="external-check", depends_on=("conclusion",),
        ), dict(source.package.parameters)),
        {"score": {"$input": "latest_receipt.score"}, "domain": {"$input": "domain"}},
        expected={"value": {"label": "high", "score": 1.8}},
    )
    model.runtime.append_node(dynamic, external, final=True)
    before_resume = dict(dynamic.execution_counts)
    ticket = model.runtime.wait_external(dynamic, {"tool": "deterministic-numeric-oracle"})
    checkpoint_path = model.runtime.export_checkpoint(dynamic, output / "meeting_checkpoint.json")
    checkpoint_document = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    restored_runtime = MeetingRuntime(model.catalog, executor=model.executor)
    dynamic = restored_runtime.import_checkpoint(checkpoint_path)
    checkpoint_info = {
        "restored_state": dynamic.state,
        "sha256": checkpoint_document["sha256"],
        "completed_counts_preserved": dynamic.execution_counts == before_resume,
    }
    restored_runtime.resume(dynamic, ticket, {"score": 1.8})
    dynamic.expectations["external-check"] = external.expected
    model.run_meeting(dynamic)
    after_resume = dict(dynamic.execution_counts)

    dynamic.segments["sealed-free"] = TraceSegment("sealed-free", 0, 0, sealed=True)
    dynamic.segments["sealed-ref"] = TraceSegment("sealed-ref", 0, 0, sealed=True, cross_references=1)
    trace_cleanup = model.runtime.clean_traces(dynamic)
    streamed = list(model.runtime.stream_output(dynamic, ("answer-part-1", "answer-part-2")))

    incremental = model.start_meeting(
        "incremental", active, task_inputs=case.inputs,
        expectations={key: case.expectations[key] for key in ("delta", "conclusion")},
        input_chunks=("a", "b", "c"),
    )
    model.run_meeting(incremental)
    incremental_result = model.runtime.incremental_input(incremental, ("a", "changed", "c"))

    world = WorldState((0.0, 1.0))
    after_rollout = world.rollout(lambda state: (state[0] + 1.0, state[1] * 2.0), 3)
    world.rollback(1)

    scheduler = MultiMeetingScheduler(max_compute_slots=1, max_resident_parameters=10)
    scheduler.register("m1", risk=1.0, resident_parameters=2)
    scheduler.register("m2", risk=0.5, resident_parameters=2)
    scheduler.waiting_external("m1")
    scheduler.resume("m1")
    scheduler.complete("m2")
    scheduler_snapshot = scheduler.snapshot()

    primary_claim = model.pool.claim(model._leases["direct"][0], guaranteed_parameters=2)
    ownership = OwnershipLedger()
    ownership_record = ownership.register("answer", "host-a")
    ownership.transfer(
        "answer", old_owner="host-a", new_owner="host-b",
        basis="sealed segment and quality recheck", expected_version=0,
    )
    stale_transfer_rejected = False
    try:
        ownership.transfer(
            "answer", old_owner="host-a", new_owner="host-c",
            basis="stale handoff", expected_version=0,
        )
    except RuntimeStateError:
        stale_transfer_rejected = True
    ownership_snapshot = {
        "owner": ownership_record.owner, "version": ownership_record.version,
        "stale_transfer_rejected": stale_transfer_rejected,
    }

    planner_parameters_before = copy.deepcopy(model.planner.experience.parameters)
    planner_grad = planner_gradient(
        model.planner, {name: 0.0 for name in FEATURES}, "keep",
    )
    expert = model.compose(direct_experience, ("affine.bias",))
    experience_parameters_before = copy.deepcopy(expert.experience.parameters)
    expert_grad = experience_gradient(
        expert, (1.0, -1.0), "demo", (direct.state[0] + 0.1, direct.state[1] - 0.1),
    )

    reloaded = PersistentManualRegistry(output / "manual_registry.json").get_active("demo-manual")
    pool = model.pool.snapshot()
    resources = model.ledger.summary()
    document = {
        "schema": "dihong.full-native-lightweight.v1",
        "scope": "small-shape mechanisms only; no training, full-size model quality or hardware advantage claim",
        "planning": {
            "action": planning_decision.action,
            "active_version": active.version,
            "active_nodes": [node.node_id for node in active.nodes],
            "planner_reference": model.planner.reference,
        },
        "direct_expert": {
            "vector": [1.0, -1.0], "knowledge_values": [0.5, -0.25], "gate": 1.0,
            **direct.to_dict(),
        },
        "dynamic_meeting": {
            "state": list(dynamic.outputs["delta"].state),
            "final_value": dynamic.outputs["external-check"].value,
            "events": dynamic.events,
        },
        "external_resume": {"ticket": ticket, "before": before_resume, "after": after_resume},
        "checkpoint": checkpoint_info,
        "claims": {
            "primary": list(primary_claim),
            "claimed_parameters": pool["claimed_parameters"],
        },
        "ownership": ownership_snapshot,
        "persistence": {
            "active_version": reloaded.version,
            "signature_match": reloaded.signature == active.signature,
        },
        "pool": pool,
        "trace_cleanup": trace_cleanup,
        "streamed_chunks": streamed,
        "incremental": incremental_result,
        "world": {
            "after_rollout": list(after_rollout), "after_rollback": list(world.state),
            "step": world.step,
        },
        "scheduler": {
            **scheduler_snapshot,
            "final_m1_state": scheduler_snapshot["meetings"]["m1"]["state"],
        },
        "resources": resources,
        "gradients": {
            "planner_bias": list(planner_grad[1]),
            "experience_bias": list(expert_grad["bias"]),
            "planner_parameters_unchanged": model.planner.experience.parameters == planner_parameters_before,
            "experience_parameters_unchanged": expert.experience.parameters == experience_parameters_before,
            "training_executed": False,
        },
        "snapshot": model.snapshot(),
    }
    document["checks"] = verify_document(document)
    document["adversarial_mutations_detected"] = adversarial_mutations_detected(document)
    document["status"] = "PASS" if all(document["checks"].values()) and document["adversarial_mutations_detected"] else "FAIL"
    (output / "result.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    verification = {
        "schema": "dihong.full-native-lightweight.verification.v1",
        "checks": verify_document(document),
        "adversarial_mutations_detected": adversarial_mutations_detected(document),
    }
    verification["status"] = "PASS" if all(verification["checks"].values()) and verification["adversarial_mutations_detected"] else "FAIL"
    (output / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return {
        "status": document["status"], "checks": len(document["checks"]),
        "verification": verification["status"], "output": str(output / "result.json"),
        "resource_samples": resources["samples"],
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]
    print(json.dumps(run_full_demo(project_root / "artifacts" / "full_demo"), ensure_ascii=False, indent=2))
