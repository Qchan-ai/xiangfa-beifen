from __future__ import annotations

import math
import unittest
from dataclasses import replace

from dihong.core.composition import ExperienceSlice, KnowledgeEntry, ParameterSlice
from dihong.core.manual import ManualGovernor
from dihong.core.planner import (
    AgendaCard,
    AgendaCardLibrary,
    NameGate,
    NativeHost,
    NativePlannerModel,
    PlanningError,
)
from dihong.core.training import (
    ReplayBuffer,
    ReplayTrace,
    TrainingRegistry,
    experience_gradient,
    planner_gradient,
)
from test_composition import experience, knowledge
from test_manual import cases_for, make_manual, ready_governor, ref


FEATURES = ("zero_nodes", "stale_knowledge", "risk", "text_hash")
ACTIONS = NativePlannerModel.DEFAULT_ACTIONS


def planner(*, remove_weight=0.0, biases=None, planning_knowledge=()) -> NativePlannerModel:
    weights = [0.0] * (len(ACTIONS) * len(FEATURES))
    weights[ACTIONS.index("remove_zero") * len(FEATURES)] = remove_weight
    params = {
        "weights": tuple(weights),
        "bias": tuple(biases or [0.0] * len(ACTIONS)),
        "knowledge_gates": {"planning.strategy": 1.0},
    }
    slice_ = ExperienceSlice(
        "experience.planner", "native agenda planning", "dihong-initial-parameters",
        "complete-planner-matrix", params,
    )
    return NativePlannerModel(
        slice_, feature_names=FEATURES, actions=ACTIONS, knowledge=planning_knowledge,
    )


def planning_entry(values) -> KnowledgeEntry:
    return KnowledgeEntry(
        "planning.strategy", "Planning strategy", "Native plan-action prior",
        ParameterSlice(
            "planning.strategy.tensor", "dihong-parameters", "complete-action-prior",
            (len(ACTIONS),), "float64", tuple(values), cap_target=1_000_000,
        ),
        ("planning",),
    )


class NativePlannerTests(unittest.TestCase):
    def test_planning_is_parameterized_and_knowledge_changes_action(self) -> None:
        manual = make_manual(include_noop=False)
        without = planner(biases=(1.0, 0.0, 0.0, 0.0, 0.0))
        with_knowledge = planner(
            biases=(1.0, 0.0, 0.0, 0.0, 0.0),
            planning_knowledge=(planning_entry((0.0, 2.0, 0.0, 0.0, 0.0)),),
        )
        self.assertEqual(without.forward({}, manual).action, "keep")
        self.assertEqual(with_knowledge.forward({}, manual).action, "remove_zero")
        self.assertEqual(with_knowledge.forward({}, manual).knowledge_references, ("planning.strategy@v1",))

    def test_native_parameter_model_proposes_and_governor_validates(self) -> None:
        _, registry, governor = ready_governor()
        model = planner(remove_weight=1.0)
        decision = governor.improve(
            "demo-manual", cases_for(),
            lambda manual, baseline: model.propose(manual, baseline, task={}),
        )
        self.assertEqual(decision.action, "promoted")
        self.assertEqual(registry.get_active("demo-manual").created_by, "dihong_native_planner")
        self.assertEqual([node.node_id for node in registry.get_active("demo-manual").nodes], ["delta", "conclusion"])

    def test_native_refresh_knowledge_uses_explicit_current_refs(self) -> None:
        catalog, registry, governor = ready_governor()
        governor.improve(
            "demo-manual", cases_for(),
            lambda manual, baseline: planner(remove_weight=1.0).propose(manual, baseline, task={}),
        )
        catalog.register(ref("v2", "v1"), (0.8, -0.4))
        governor.recheck_knowledge("affine.bias", "v2")
        biases = [0.0] * len(ACTIONS)
        biases[ACTIONS.index("refresh_knowledge")] = 2.0
        model = planner(biases=biases)
        decision = governor.improve(
            "demo-manual", cases_for("v2"),
            lambda manual, baseline: model.propose(
                manual, baseline, task={"available_knowledge": {"affine.bias": ref("v2", "v1")}}
            ),
        )
        self.assertEqual(decision.action, "promoted")
        self.assertEqual(registry.get_active("demo-manual").knowledge_versions["affine.bias"], "v2")

    def test_host_reuses_named_card_or_freshly_composes_dag(self) -> None:
        manual = make_manual()
        cards = AgendaCardLibrary()
        cards.register(AgendaCard("card.answer", ("reasoning",), ("answer",), manual))
        host = NativeHost(planner(remove_weight=1.0), cards)
        reused = host.plan({"names": ("reasoning",), "needs": ("answer",)})
        self.assertEqual(reused.nodes, manual.nodes)
        fresh = host.plan({
            "names": (), "needs": (), "text": "new task",
            "candidate_nodes": manual.nodes, "final_node": "conclusion",
            "selection_threshold": 0.0,
        })
        self.assertEqual(fresh.created_by, "dihong_native_planner")
        self.assertEqual(fresh.final_node, "conclusion")
        self.assertEqual(len(fresh.nodes), 3)

    def test_name_gate_does_not_read_unnamed_pools(self) -> None:
        gate = NameGate()
        manual = make_manual()
        gate.register("reasoning", manual.nodes[:1])
        gate.register("unused", manual.nodes[1:])
        selected = gate.select("reasoning", planner(), {"selection_threshold": 0.0})
        self.assertEqual([node.node_id for node in selected], ["delta"])
        self.assertEqual(gate.reads, ["reasoning"])
        with self.assertRaises(PlanningError):
            gate.select("other", planner(), {})
        self.assertEqual(gate.reads, ["reasoning"])

    def test_gradients_are_real_but_do_not_update_parameters(self) -> None:
        model = planner(remove_weight=0.2)
        features = {name: 0.5 for name in FEATURES}
        before = model.experience.parameters
        grad_w, grad_b = planner_gradient(model, features, "remove_zero")
        self.assertEqual(len(grad_w), len(before["weights"]))
        self.assertTrue(math.isclose(sum(grad_b), 0.0, abs_tol=1e-12))
        self.assertLess(grad_b[ACTIONS.index("remove_zero")], 0.0)
        self.assertEqual(model.experience.parameters, before)

    def test_experience_gradient_targets_shared_knowledge_use(self) -> None:
        from dihong.core.composition import KnowledgeLibrary, ExpertFactory
        library = KnowledgeLibrary()
        library.register(knowledge("base", (0.0, 0.0), title="Base"))
        library.register(knowledge("k1", (0.5, -0.25)))
        expert = ExpertFactory(library).compose(experience(), ("k1",))
        current = expert.forward((1.0, -1.0), domain="demo").state
        zero = experience_gradient(expert, (1.0, -1.0), "demo", current)
        self.assertTrue(all(value == 0.0 for value in zero["weights"]))
        changed = experience_gradient(expert, (1.0, -1.0), "demo", (0.0, 0.0))
        self.assertNotEqual(changed["knowledge_gates"]["k1"], 0.0)
        self.assertEqual(expert.knowledge[0].parameter.values, (0.5, -0.25))

    def test_offline_training_registry_replays_and_rolls_back_with_validation(self) -> None:
        registry = TrainingRegistry()
        initial = experience()
        registry.register(initial)
        candidate = replace(initial, version="v2")
        record = registry.promote(
            candidate, (lambda _item: 1.0, lambda _item: 1.0),
            knowledge_versions={"k1": "v1"}, expected_knowledge_versions={"k1": "v1"},
        )
        self.assertEqual(record.version, 2)
        rolled = registry.rollback(
            initial.experience_id, 1, (lambda _item: 1.0,),
            knowledge_versions={"k1": "v1"}, expected_knowledge_versions={"k1": "v1"},
        )
        self.assertEqual(rolled.version, 3)
        replay = ReplayBuffer()
        replay.append(ReplayTrace("t1", {"value": 1.0}, {"k1": "v1"}, 0.8))
        self.assertTrue(replay.replay(lambda payload: payload["value"], {"k1": "v1"})[0]["passed"])
        self.assertFalse(replay.replay(lambda payload: payload["value"], {"k1": "v2"})[0]["passed"])


if __name__ == "__main__":
    unittest.main()
