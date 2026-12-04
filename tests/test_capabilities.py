import unittest
from dataclasses import replace

from dihong.core.capabilities import CapabilityError, ExperienceCapabilityCatalog, default_capability_layers
from dihong.core.general_operators import NativeOperatorExecutor


class ExperienceCapabilityTests(unittest.TestCase):
    def setUp(self):
        self.defaults = default_capability_layers()
        operators = NativeOperatorExecutor.available_operators()
        self.catalog = ExperienceCapabilityCatalog(operators)
        for layer in self.defaults:
            self.catalog.register(layer)

    def test_initial_layers_are_not_a_fixed_ceiling(self):
        initial = len(self.catalog)
        self.assertGreaterEqual(initial, 20)
        for index in range(128):
            self.catalog.register(replace(self.defaults[0], capability_id=f"custom.{index}", intent=f"custom criterion {index}"))
        self.assertEqual(len(self.catalog), initial + 128)
        self.assertIsNone(self.catalog.snapshot()["fixed_layer_limit"])
        self.assertEqual(self.catalog.snapshot()["native_task_ready_layers"], 0)

    def test_same_name_with_different_oracle_is_a_distinct_layer(self):
        layer = replace(self.defaults[0], capability_id="custom.oracle", quality_gates=("task_oracle", "a_new_real_oracle"))
        self.catalog.register(layer)
        self.assertTrue(self.catalog.assess(layer.capability_id)["operator_ready"])

    def test_missing_operator_and_untrained_states_stay_explicit(self):
        layer = replace(self.defaults[0], capability_id="custom.missing", required_operators=("operator_not_implemented",))
        self.catalog.register(layer)
        status = self.catalog.assess(layer.capability_id, real_task_validated=True)
        self.assertFalse(status["operator_ready"])
        self.assertFalse(status["native_task_ready"])
        self.assertEqual(status["missing_operators"], ["operator_not_implemented"])
        ready = replace(self.defaults[0], capability_id="custom.ready", donor_refs=("local:donor",), needs_semantic_adapter=False, needs_experience_training=False)
        self.catalog.register(ready)
        self.assertFalse(self.catalog.assess(ready.capability_id)["native_task_ready"])
        self.assertTrue(self.catalog.assess(ready.capability_id, real_task_validated=True)["native_task_ready"])

    def test_versions_duplicates_and_search(self):
        with self.assertRaises(CapabilityError):
            self.catalog.register(self.defaults[0])
        with self.assertRaises(CapabilityError):
            self.catalog.register(replace(self.defaults[0], version="v2"))
        self.catalog.register(replace(self.defaults[0], version="v2"), supersedes="v1")
        self.assertEqual(self.catalog.get("language.generation").version, "v2")
        self.assertEqual(self.catalog.search("reasoning")[0].capability_id, "language.generation")
        self.assertIn("speech.synthesis", {layer.capability_id for layer in self.catalog.search(modality="audio")})


if __name__ == "__main__":
    unittest.main()
