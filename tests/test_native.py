from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from dihong.native.demo import run_demo
from dihong.native.engine import NativeMoeEngine, ffn_displacement, mean_axes
from dihong.native.library import BindingTable, KnowledgeLibrary
from dihong.native.specs import (
    EXPERT_PARAMETER_LIMIT,
    KNOWLEDGE_PARAMETER_LIMIT,
    ContractError,
    ExpertHierarchy,
    ExpertSlice,
    KnowledgeAddress,
    KnowledgeAdmission,
    KnowledgeEntry,
    ParameterBuffer,
    check_parameter_limit,
)


PARTS = ("识", "语", "数学", "代数", "线性", "仿射")
ADDRESS_1 = KnowledgeAddress(PARTS + ("偏置",))
ADDRESS_2 = KnowledgeAddress(PARTS + ("缩放",))
ADMISSION = KnowledgeAdmission(True, True, True, True)


def buffer(shape: tuple[int, ...], values: tuple[float, ...]) -> ParameterBuffer:
    return ParameterBuffer(shape=shape, values=values)


def make_expert(name: str, axis: tuple[float, float] = (0.0, 0.0), nonzero_ffn: bool = False) -> ExpertSlice:
    values = (1.0, 0.0, 0.0, 1.0) if nonzero_ffn else (0.0, 0.0, 0.0, 0.0)
    return ExpertSlice(
        name=name,
        hidden=2,
        intermediate=2,
        gate=buffer((2, 2), values),
        up=buffer((2, 2), values),
        down=buffer((2, 2), values),
        direct_axes=(buffer((2,), axis),),
    )


def make_library() -> KnowledgeLibrary:
    library = KnowledgeLibrary()
    for depth in range(1, 7):
        address = KnowledgeAddress(PARTS[:depth])
        library.define_parent(address, f"定义：{'/'.join(address.parts)}")
    library.add(
        KnowledgeEntry(ADDRESS_1, "仿射变换中的偏置项", buffer((2,), (0.4, -0.2))),
        ADMISSION,
    )
    library.add(
        KnowledgeEntry(ADDRESS_2, "仿射变换中的缩放项", buffer((2,), (0.2, 0.6))),
        ADMISSION,
    )
    return library


def make_hierarchy(
    second_root: bool = False, root_axis: tuple[float, float] = (1.0, 0.0)
) -> ExpertHierarchy:
    hierarchy = ExpertHierarchy()
    hierarchy.add_root(make_expert("L1", root_axis))
    for level in range(2, 7):
        hierarchy.add_child(f"L{level - 1}", make_expert(f"L{level}"))
    hierarchy.add_child("L6", make_expert("L7A"))
    hierarchy.add_child("L6", make_expert("L7B"))
    if second_root:
        hierarchy.add_root(make_expert("R1", (-1.0, 0.0)))
        for level in range(2, 8):
            hierarchy.add_child(f"R{level - 1}", make_expert(f"R{level}"))
    hierarchy.validate_complete()
    return hierarchy


class NativeContractTests(unittest.TestCase):
    def test_parameter_limits_are_caps_not_allocation_targets(self) -> None:
        check_parameter_limit(EXPERT_PARAMETER_LIMIT, EXPERT_PARAMETER_LIMIT, "expert")
        check_parameter_limit(1, EXPERT_PARAMETER_LIMIT, "expert")
        with self.assertRaises(ContractError):
            check_parameter_limit(EXPERT_PARAMETER_LIMIT + 1, EXPERT_PARAMETER_LIMIT, "expert")
        with self.assertRaises(ContractError):
            check_parameter_limit(KNOWLEDGE_PARAMETER_LIMIT + 1, KNOWLEDGE_PARAMETER_LIMIT, "knowledge")
        with self.assertRaises(ContractError):
            buffer((2, 2), (1.0, 2.0))

    def test_knowledge_entry_has_only_address_what_and_parameters(self) -> None:
        self.assertEqual(
            {field.name for field in dataclasses.fields(KnowledgeEntry)},
            {"address", "what", "parameters"},
        )
        library = KnowledgeLibrary()
        with self.assertRaises(ContractError):
            library.add(KnowledgeEntry(ADDRESS_1, "偏置", buffer((2,), (1.0, 2.0))), ADMISSION)
        self.assertEqual(library.graph(), {})

    def test_knowledge_requires_full_address_parents_and_four_admissions(self) -> None:
        library = KnowledgeLibrary()
        for depth in range(1, 7):
            library.define_parent(KnowledgeAddress(PARTS[:depth]), "有内容的父节点")
        entry = KnowledgeEntry(ADDRESS_1, "偏置项", buffer((2,), (1.0, 2.0)))
        for index in range(4):
            flags = [True] * 4
            flags[index] = False
            with self.assertRaises(ContractError):
                library.add(entry, KnowledgeAdmission(*flags))
        self.assertEqual(len(library.graph()), 6)
        self.assertNotIn(ADDRESS_1.key, library.graph())
        library.add(entry, ADMISSION)
        with self.assertRaises(ContractError):
            library.add(entry, ADMISSION)
        with self.assertRaises(ContractError):
            KnowledgeEntry(KnowledgeAddress(PARTS[:6]), "不足七级", buffer((2,), (1.0, 2.0)))

    def test_binding_is_one_to_many_cross_branch_and_shared_by_reference(self) -> None:
        library = make_library()
        bindings = BindingTable()
        bindings.bind("expert-a", KnowledgeAddress(PARTS))
        bindings.bind("expert-b", ADDRESS_1)
        resolved_a = bindings.resolve("expert-a", library)
        resolved_b = bindings.resolve("expert-b", library)
        self.assertEqual([entry.address for entry in resolved_a], [ADDRESS_1, ADDRESS_2])
        self.assertEqual(len(resolved_b), 1)
        self.assertIs(resolved_a[0], resolved_b[0])
        self.assertIs(resolved_a[0].parameters, resolved_b[0].parameters)

    def test_replacement_is_explicit_and_leaves_no_revision_fields(self) -> None:
        library = make_library()
        replacement = KnowledgeEntry(ADDRESS_1, "新的正确定义", buffer((2,), (0.8, -0.4)))
        library.replace(replacement, ADMISSION)
        self.assertEqual(library.entry(ADDRESS_1).what, "新的正确定义")
        self.assertEqual(library.entry(ADDRESS_1).parameters.values, (0.8, -0.4))
        self.assertEqual(len(library.graph()), 8)
        self.assertNotIn("history", library.entry(ADDRESS_1).__dict__)

    def test_hierarchy_has_unique_names_and_complete_seven_levels(self) -> None:
        hierarchy = make_hierarchy()
        self.assertEqual(hierarchy.depth("L7A"), 7)
        with self.assertRaises(ContractError):
            hierarchy.add_child("L6", make_expert("L1"))
        incomplete = ExpertHierarchy()
        incomplete.add_root(make_expert("only-root"))
        with self.assertRaises(ContractError):
            incomplete.validate_complete()

    def test_router_stays_inside_selected_parents_and_noise_can_flip_next_segment(self) -> None:
        hierarchy = make_hierarchy(second_root=True)
        engine = NativeMoeEngine()
        library = make_library()
        seats = (1, 1, 1, 1, 1, 1, 1)
        first = engine.forward(hierarchy, BindingTable(), library, (1.0, 0.0), seats, mean_axes)
        self.assertTrue(all(item.name.startswith("L") for item in first.selected))
        self.assertEqual(first.selected[-1].name, "L7A")
        second = engine.forward(
            hierarchy, BindingTable(), library, (1.0, 0.0), seats, mean_axes, noise={"R1": 3.0}
        )
        self.assertTrue(all(item.name.startswith("R") for item in second.selected))
        self.assertEqual(second.selected[-1].name, "R7")

    def test_global_softmax_weighted_residual_and_real_knowledge_participation(self) -> None:
        hierarchy = make_hierarchy(root_axis=(0.0, 0.0))
        library = make_library()
        bindings = BindingTable()
        bindings.bind("L7A", ADDRESS_1)
        bindings.bind("L7B", ADDRESS_2)
        result = NativeMoeEngine().forward(
            hierarchy, bindings, library, (1.0, -1.0), (1, 1, 1, 1, 1, 1, 2), mean_axes
        )
        self.assertEqual(len(result.selected), 8)
        self.assertTrue(math.isclose(sum(item.weight for item in result.selected), 1.0))
        self.assertTrue(all(math.isclose(item.weight, 1.0 / 8.0) for item in result.selected))
        self.assertTrue(math.isclose(result.output[0], 1.075, abs_tol=1e-12))
        self.assertTrue(math.isclose(result.output[1], -0.95, abs_tol=1e-12))
        self.assertEqual(result.unique_knowledge_addresses, (ADDRESS_1, ADDRESS_2))
        without_knowledge = NativeMoeEngine().forward(
            hierarchy, BindingTable(), library, (1.0, -1.0), (1, 1, 1, 1, 1, 1, 2), mean_axes
        )
        self.assertEqual(without_knowledge.output, (1.0, -1.0))
        self.assertNotEqual(result.output, without_knowledge.output)

    def test_generic_ffn_operator_runs_without_expert_specific_code(self) -> None:
        expert = make_expert("generic", nonzero_ffn=True)
        result = ffn_displacement(expert, (1.0, 2.0))
        for index, value in enumerate((1.0, 2.0)):
            expected = (value / (1.0 + math.exp(-value))) * value
            self.assertTrue(math.isclose(result[index], expected, abs_tol=1e-12))
        self.assertFalse(hasattr(expert, "run"))

    def test_insufficient_candidates_do_not_trigger_online_growth(self) -> None:
        hierarchy = make_hierarchy()
        result = NativeMoeEngine().forward(
            hierarchy, BindingTable(), make_library(), (1.0, 0.0), (5, 5, 5, 5, 5, 5, 5), mean_axes
        )
        self.assertEqual(len(result.selected), 8)
        self.assertEqual(len(hierarchy.expert_names()), 8)

    def test_growth_copy_is_separate_offline_action(self) -> None:
        hierarchy = make_hierarchy()
        original = hierarchy.get("L6")
        copied = hierarchy.copy_child("L6", "L7C")
        self.assertEqual(copied.name, "L7C")
        self.assertIsNot(copied, original)
        self.assertEqual(copied.gate.values, original.gate.values)
        self.assertEqual(hierarchy.depth("L7C"), 7)
        with self.assertRaises(ContractError):
            hierarchy.copy_child("L7C", "too-deep")

    def test_missing_binding_and_extreme_activation_are_safe(self) -> None:
        library = make_library()
        bindings = BindingTable()
        bindings.bind("expert-a", KnowledgeAddress(PARTS + ("不存在",)))
        with self.assertRaises(ContractError):
            bindings.resolve("expert-a", library)
        expert = ExpertSlice(
            name="extreme",
            hidden=2,
            intermediate=2,
            gate=buffer((2, 2), (-1000.0, 0.0, 0.0, 0.0)),
            up=buffer((2, 2), (0.0, 0.0, 0.0, 0.0)),
            down=buffer((2, 2), (0.0, 0.0, 0.0, 0.0)),
            direct_axes=(buffer((2,), (0.0, 0.0)),),
        )
        self.assertTrue(all(math.isfinite(value) for value in ffn_displacement(expert, (1.0, 0.0))))

    def test_public_demo_writes_verifiable_native_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "native"
            summary = run_demo(output)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["selected_experts"], 8)
            self.assertEqual(summary["unique_knowledge_entries"], 2)
            self.assertEqual(summary["expert_parameter_limit"], EXPERT_PARAMETER_LIMIT)
            self.assertEqual(summary["knowledge_parameter_limit"], KNOWLEDGE_PARAMETER_LIMIT)
            saved = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["output"], summary["output"])
            self.assertEqual(len(saved["knowledge_usage"]), 2)
            self.assertTrue(saved["checks"]["weights_sum_to_one"])


if __name__ == "__main__":
    unittest.main()
