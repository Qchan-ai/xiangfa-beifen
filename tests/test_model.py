from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from dihong.core.composition import ExperienceSlice, KnowledgeLibrary
from dihong.core.contracts import KnowledgeRef, Package
from dihong.core.manual import ManualError, ManualRegistry, ManualValidator
from dihong.core.meeting import AgendaNode
from dihong.core.model import DihongModel
from dihong.core.persistence import PersistentManualRegistry
from test_composition import knowledge
from test_manual import cases_for, make_manual, ready_governor
from test_planner import planner


class PersistenceTests(unittest.TestCase):
    def test_registry_reloads_exact_manual_and_active_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.json"
            first = PersistentManualRegistry(path)
            second = PersistentManualRegistry(path)
            original = first.register_initial(make_manual())
            restored = second.get_active("demo-manual")
            self.assertEqual(restored.signature, original.signature)
            self.assertEqual(second.status("demo-manual", 1), "active")
            self.assertTrue(path.with_suffix(".json.lock").exists())

    def test_independent_process_writes_and_parent_reads_committed_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.json"
            parent = PersistentManualRegistry(path)
            parent.register_initial(make_manual())
            code = (
                "from dihong.core.persistence import PersistentManualRegistry; "
                f"registry = PersistentManualRegistry({str(path)!r}); "
                "registry.mark_needs_recheck('demo-manual', 'independent process check')"
            )
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
            completed = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True,
                env=environment, timeout=20, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(parent.status("demo-manual", 1), "needs_recheck")

    def test_stale_parent_cannot_promote_over_another_registry_instance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registry.json"
            first = PersistentManualRegistry(path)
            second = PersistentManualRegistry(path)
            first.register_initial(make_manual())
            base = first.current("demo-manual")
            candidate1 = first.submit(replace(base, reason="first candidate"))
            candidate2 = second.submit(replace(base, reason="stale second candidate"))
            catalog, _, _ = ready_governor()
            validator = ManualValidator(catalog)
            evaluation1 = validator.evaluate(candidate1, cases_for())
            evaluation2 = validator.evaluate(candidate2, cases_for())
            self.assertTrue(evaluation1.passed)
            self.assertTrue(evaluation2.passed)
            first.promote_validated(candidate1, evaluation1)
            self.assertEqual(second.current("demo-manual").version, 2)
            with self.assertRaisesRegex(ManualError, "stale"):
                second.promote_validated(candidate2, evaluation2)
            self.assertEqual(first.current("demo-manual").version, 2)

    def test_new_node_cannot_smuggle_expert_weights_under_new_identity(self) -> None:
        _, registry, governor = ready_governor()

        def add_weighted_node(manual, _baseline):
            draft = copy.deepcopy(manual)
            source = draft.nodes[0]
            package = Package(
                replace(source.package.contract, package_id="new-expert"),
                {"weights": (1.0, 0.0, 0.0, 1.0), "bias": (0.0, 0.0)},
            )
            draft.nodes = (*draft.nodes, AgendaNode("new-expert", package, {"vector": (1.0, 2.0)}))
            return draft

        with self.assertRaisesRegex(ManualError, "fresh identity"):
            governor.improve("demo-manual", cases_for(), add_weighted_node)
        self.assertEqual(registry.current("demo-manual").version, 1)


class NativeModelIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.library = KnowledgeLibrary()
        self.library.register(knowledge("base", (0.0, 0.0), title="Base"))
        self.library.register(knowledge("k1", (0.5, -0.25)))

    def model(self) -> DihongModel:
        return DihongModel(self.library, planner(remove_weight=1.0), pool_capacity_parameters=100)

    def test_direct_composite_and_meeting_use_same_parameters_and_result(self) -> None:
        model = self.model()
        experience = ExperienceSlice(
            "experience.shared", "shared knowledge use", "local-pretrained", "complete-matrix",
            {
                "weights": (0.0, 0.0, 0.0, 0.0), "bias": (0.0, 0.0),
                "knowledge_gates": {"k1": 2.0},
            },
        )
        model.register_experience(experience)
        direct = model.forward_expert(
            experience, ("k1",), (1.0, -1.0), domain="demo", meeting_id="direct",
        )
        ref = KnowledgeRef("k1", "v1", "demo")
        package = Package(
            replace(
                make_manual().nodes[0].package.contract,
                package_id="expert", operator="affine_shared_v1", knowledge_refs=(ref,),
            ),
            copy.deepcopy(dict(experience.parameters)),
        )
        from dihong.core.manual import ExecutionManual
        manual = ExecutionManual(
            "composite", 1, 0,
            (AgendaNode("expert", package, {"vector": {"$input": "vector"}, "domain": {"$input": "domain"}}),),
            "expert", "test", "compare direct and meeting composite execution",
        )
        session = model.start_meeting(
            "meeting", manual, task_inputs={"vector": (1.0, -1.0), "domain": "demo"},
            expectations={"expert": {"value": direct.delta, "state": direct.state}},
        )
        model.run_meeting(session)
        output = session.outputs["expert"]
        self.assertEqual(output.value, direct.delta)
        self.assertEqual(output.state, direct.state)
        self.assertIs(output.knowledge_usage[0].parameters, self.library.get("k1").parameter.values)
        self.assertEqual(model.pool.snapshot()["loads"], 1)
        self.assertGreaterEqual(model.pool.snapshot()["hits"], 1)

    def test_top_level_improvement_uses_native_planner_and_real_validation(self) -> None:
        self.library.register(knowledge("affine.bias", (0.5, -0.25)))
        model = self.model()
        model.registry.register_initial(make_manual())
        decision = model.improve("demo-manual", cases_for(), task={})
        self.assertEqual(decision.action, "promoted")
        self.assertEqual(
            [node.node_id for node in model.registry.get_active("demo-manual").nodes],
            ["delta", "conclusion"],
        )
        self.assertFalse(model.snapshot()["external_model"])

    def test_two_experts_share_one_pool_object_and_one_load(self) -> None:
        model = self.model()
        first = ExperienceSlice(
            "e1", "first", "local", "matrix",
            {"weights": (0.0,) * 4, "bias": (0.0, 0.0), "knowledge_gates": {"k1": 1.0}},
        )
        second = ExperienceSlice(
            "e2", "second", "local", "matrix",
            {"weights": (0.0,) * 4, "bias": (0.0, 0.0), "knowledge_gates": {"k1": 2.0}},
        )
        left = model.forward_expert(first, ("k1",), (1.0, 2.0), domain="demo", meeting_id="m1")
        right = model.forward_expert(second, ("k1",), (1.0, 2.0), domain="demo", meeting_id="m2")
        self.assertNotEqual(left.state, right.state)
        snapshot = model.pool.snapshot()
        self.assertEqual(snapshot["loads"], 1)
        self.assertEqual(snapshot["hits"], 1)
        self.assertEqual(snapshot["resident_parameters"], 2)

    def test_capability_catalog_and_primitive_are_owned_by_the_native_model(self) -> None:
        model = self.model()
        self.assertGreaterEqual(len(model.capabilities), 20)
        self.assertTrue(model.capability_status("language.generation")["operator_ready"])
        self.assertFalse(model.capability_status("language.generation")["native_task_ready"])
        self.assertEqual(model.run_primitive("linear", [2, 3], {"weights": [[1, 1]], "bias": [0]}), [5.0])
        self.assertIsNone(model.snapshot()["capabilities"]["fixed_layer_limit"])


if __name__ == "__main__":
    unittest.main()
