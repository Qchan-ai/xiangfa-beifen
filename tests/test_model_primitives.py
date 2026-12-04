import math
import unittest

from dihong.core.contracts import ContractError, KnowledgeActivation, KnowledgeRef, Package, PackageContract
from dihong.core.general_operators import NativeOperatorExecutor
from dihong.core.model_primitives import PRIMITIVES


class NativeModelPrimitiveTests(unittest.TestCase):
    def run_primitive(self, name, inputs, **parameters):
        return NativeOperatorExecutor.execute_primitive(name, inputs, parameters)

    def test_language_primitives(self):
        self.assertEqual(self.run_primitive("linear", [1, 2], weights=[[1, 0], [0, 1], [1, 1]], bias=[0.5, -0.5, 0]), [1.5, 1.5, 3.0])
        self.assertEqual(self.run_primitive("embedding", [1, 0], table=[[1, 2], [3, 4]]), [[3, 4], [1, 2]])
        normalized = self.run_primitive("rms_norm", [3, 4], weight=[1, 1], eps=1e-12)
        self.assertAlmostEqual(math.fsum(value * value for value in normalized) / 2, 1.0, places=6)
        layered = self.run_primitive("layer_norm", [1, 3], weight=[1, 1], bias=[0, 0], eps=1e-12)
        self.assertAlmostEqual(math.fsum(layered), 0.0, places=6)
        self.assertEqual(self.run_primitive("rope_interleaved", [1, 2], position=0), [1, 2])
        self.assertEqual(self.run_primitive("swiglu", [0, 1], up=[2, 3]), [0.0, 3 / (1 + math.exp(-1))])
        self.assertEqual(self.run_primitive("swiglu", [-10000, -10000], up=[1, 1]), [0.0, 0.0])
        probabilities = self.run_primitive("softmax", [1, 2])
        self.assertAlmostEqual(math.fsum(probabilities), 1.0)
        self.assertAlmostEqual(self.run_primitive("gelu", [1.0])[0], 0.8413447461)
        self.assertAlmostEqual(self.run_primitive("gelu", [1.0], approximation="tanh")[0], 0.8411920176)
        self.assertEqual(self.run_primitive("categorical", [1, 3, 2])["index"], 1)
        first = self.run_primitive("categorical", [1, 3, 2], seed=9)
        self.assertEqual(first, self.run_primitive("categorical", [1, 3, 2], seed=9))

    def test_attention_convolution_and_generation_primitives(self):
        causal = self.run_primitive("attention", [[1, 0], [0, 1]], keys=[[1, 0], [0, 1]], values=[[10, 0], [0, 20]], causal=True)
        self.assertEqual(causal[0], [10.0, 0.0])
        self.assertEqual(self.run_primitive("conv2d", [[1] * 3 for _ in range(3)], kernel=[[1, 1], [1, 1]]), [[4.0, 4.0], [4.0, 4.0]])
        self.assertEqual(self.run_primitive("nearest_upsample2d", [[1, 2]], scale=2), [[1, 1, 2, 2], [1, 1, 2, 2]])
        stepped = self.run_primitive("diffusion_euler_step", [1, 2], prediction=[0.5, -1], step_size=0.1)
        self.assertAlmostEqual(stepped[0], 0.95)
        self.assertAlmostEqual(stepped[1], 2.1)
        self.assertEqual(self.run_primitive("state_transition", [1, 2], action=[3], weights=[[1, 0, 0], [0, 1, 0]], bias=[0, 0]), [1.0, 2.0])

    def test_speech_perception_and_ranking_primitives(self):
        logits = [[9, 1], [1, 9], [1, 9], [9, 1], [1, 9]]
        self.assertEqual(self.run_primitive("ctc_greedy", logits, blank=0), [1, 1])
        boxes = [[0, 0, 2, 2], [0, 0, 2, 2], [3, 3, 4, 4]]
        self.assertEqual(self.run_primitive("detection_nms", boxes, scores=[0.9, 0.8, 0.7], iou_threshold=0.5), [0, 2])
        ranked = self.run_primitive("cosine_rank", [1, 0], candidates=[[0, 1], [1, 0]], top_k=1)
        self.assertEqual(ranked[0]["index"], 1)

    def test_real_executor_entry_and_knowledge_rejection(self):
        package = Package(
            PackageContract("linear-demo", "v1", "linear", "artifact", "out", "replace", quality_gates=("task_oracle",)),
            {"weights": [[2, 0]], "bias": [1]},
        )
        executor = NativeOperatorExecutor()
        result = executor.execute(package, {"value": [3, 4]}, ())
        self.assertEqual(result.value, [7.0])
        self.assertEqual(result.metrics["execution_scope"], "small_shape_primitive")
        activation = KnowledgeActivation(KnowledgeRef("k", "v1", "demo"), (1.0,), 0)
        with self.assertRaises(ContractError):
            executor.execute(package, {"value": [3, 4], "domain": "demo"}, (activation,))

    def test_no_unknown_primitive_silent_path(self):
        with self.assertRaises(ContractError):
            NativeOperatorExecutor.execute_primitive("not_registered", [], {})
        self.assertEqual(set(PRIMITIVES) - NativeOperatorExecutor.available_operators(), set())


if __name__ == "__main__":
    unittest.main()
