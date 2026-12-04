from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dihong.core.composition import (
    CompositionError,
    ExperienceSlice,
    ExpertFactory,
    KnowledgeEntry,
    KnowledgeLibrary,
    ParameterSlice,
    import_parameter_slice,
    partition_rows,
    reconstruct_rows,
)


def parameter(slice_id: str, values, *, cap: int = 1_000_000, shape=None) -> ParameterSlice:
    return ParameterSlice(
        slice_id, "local-pretrained-parameters", "complete-vector", shape or (len(values),),
        "float64", tuple(values), cap_target=cap,
    )


def knowledge(entry_id: str, values, *, title="Affine bias", domains=("demo",), supersedes="") -> KnowledgeEntry:
    version = "v2" if supersedes else "v1"
    base = parameter(f"{entry_id}.tensor", values)
    versioned = ParameterSlice(
        base.slice_id, base.source_ref, base.natural_boundary, base.shape, base.dtype,
        base.values, version=version, cap_target=base.cap_target,
    )
    return KnowledgeEntry(
        entry_id, title, "Complete reusable semantic parameter entry",
        versioned, domains, ("related:base",) if entry_id != "base" else (),
        supersedes=supersedes,
    )


def experience(gates=None) -> ExperienceSlice:
    return ExperienceSlice(
        "experience.affine", "knowledge-weighted affine use", "local-pretrained-parameters",
        "complete-affine-operator", {
            "weights": (1.0, 0.0, 0.0, 1.0),
            "bias": (0.0, 0.0),
            "knowledge_gates": gates or {"k1": 1.0},
        },
    )


class CompositionTests(unittest.TestCase):
    def test_natural_row_partition_allows_smaller_and_reconstructs_exactly(self) -> None:
        source = ParameterSlice(
            "matrix", "local-model-weights", "complete-ffn-matrix", (5, 2), "float64",
            tuple(float(value) for value in range(10)), cap_target=10,
        )
        parts = partition_rows(source, max_parameters=4)
        self.assertEqual([part.shape for part in parts], [(2, 2), (2, 2), (1, 2)])
        self.assertTrue(all(part.parameter_count <= 4 for part in parts))
        shape, values = reconstruct_rows(parts)
        self.assertEqual(shape, source.shape)
        self.assertEqual(values, source.values)

    def test_natural_over_cap_structure_requires_exception_not_hard_cut(self) -> None:
        source = ParameterSlice(
            "wide-row", "local-model-weights", "one-indivisible-row", (1, 3), "float64",
            (1.0, 2.0, 3.0), cap_target=3,
        )
        with self.assertRaises(CompositionError):
            partition_rows(source, max_parameters=2)
        parts = partition_rows(source, max_parameters=2, cap_exception="indivisible pretrained row")
        self.assertEqual(parts[0].parameter_count, 3)
        self.assertEqual(parts[0].cap_exception, "indivisible pretrained row")

    def test_shared_knowledge_is_not_copied_between_composite_experts(self) -> None:
        library = KnowledgeLibrary()
        library.register(knowledge("base", (0.0, 0.0), title="Base"))
        library.register(knowledge("k1", (0.5, -0.25)))
        factory = ExpertFactory(library)
        first = factory.compose(experience(), ("k1@v1",))
        second = factory.compose(experience({"k1": 2.0}), ("k1@v1",))
        self.assertIs(first.knowledge[0], second.knowledge[0])
        self.assertEqual(first.forward((1.0, -1.0), domain="demo").state, (2.5, -2.25))
        self.assertEqual(second.forward((1.0, -1.0), domain="demo").state, (3.0, -2.5))
        self.assertEqual(first.unique_resident_parameters, 2)

    def test_knowledge_ablation_changes_actual_output_and_evidence(self) -> None:
        library = KnowledgeLibrary()
        library.register(knowledge("base", (0.0, 0.0), title="Base"))
        library.register(knowledge("k1", (0.5, -0.25)))
        factory = ExpertFactory(library)
        with_knowledge = factory.compose(experience(), ("k1",)).forward((1.0, -1.0), domain="demo")
        without_knowledge = factory.compose(experience({}), ()).forward((1.0, -1.0), domain="demo")
        self.assertNotEqual(with_knowledge.state, without_knowledge.state)
        self.assertEqual(without_knowledge.evidence, ())
        self.assertIn("k1/v1", with_knowledge.evidence[0])
        self.assertEqual(with_knowledge.effective_parameters, 9)

    def test_missing_domain_and_stale_version_fail(self) -> None:
        library = KnowledgeLibrary()
        library.register(knowledge("base", (0.0, 0.0), title="Base"))
        library.register(knowledge("k1", (0.5, -0.25)))
        factory = ExpertFactory(library)
        expert = factory.compose(experience(), ("k1",))
        with self.assertRaises(CompositionError):
            expert.forward((1.0, -1.0), domain="other")
        library.register(knowledge("k1", (0.8, -0.4), supersedes="v1"))
        with self.assertRaises(CompositionError):
            library.get("k1", "v1")
        self.assertEqual(library.get("k1").parameter.values, (0.8, -0.4))

    def test_encyclopedia_search_and_relations_are_validated(self) -> None:
        library = KnowledgeLibrary()
        library.register(knowledge("base", (0.0, 0.0), title="Base"))
        library.register(knowledge("k1", (0.5, -0.25), title="Affine usable bias"))
        library.validate_relations()
        self.assertEqual([entry.entry_id for entry in library.search("usable bias")], ["k1"])
        broken = KnowledgeLibrary()
        broken.register(knowledge("orphan", (1.0, 2.0)))
        with self.assertRaises(CompositionError):
            broken.validate_relations()

    def test_offline_import_reads_parameters_without_a_source_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slice.json"
            path.write_text(json.dumps({
                "slice_id": "imported", "source_ref": "local-file-only", "shape": [2],
                "dtype": "float32", "values": [0.25, -0.5], "cap_target": 100,
            }), encoding="utf-8")
            loaded = import_parameter_slice(path, natural_boundary="complete-source-vector")
        self.assertEqual(loaded.values, (0.25, -0.5))
        self.assertEqual(loaded.natural_boundary, "complete-source-vector")


if __name__ == "__main__":
    unittest.main()
