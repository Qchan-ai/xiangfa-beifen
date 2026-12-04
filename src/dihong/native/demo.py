"""Small, deterministic native parameter-slice demonstration."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dihong.native.engine import NativeMoeEngine, mean_axes
from dihong.native.library import BindingTable, KnowledgeLibrary
from dihong.native.specs import (
    EXPERT_PARAMETER_LIMIT,
    KNOWLEDGE_PARAMETER_LIMIT,
    ExpertHierarchy,
    ExpertSlice,
    KnowledgeAddress,
    KnowledgeAdmission,
    KnowledgeEntry,
    ParameterBuffer,
)


def _expert(name: str) -> ExpertSlice:
    zero_matrix = ParameterBuffer((2, 2), (0.0, 0.0, 0.0, 0.0))
    return ExpertSlice(
        name=name,
        hidden=2,
        intermediate=2,
        gate=zero_matrix,
        up=zero_matrix,
        down=zero_matrix,
        direct_axes=(ParameterBuffer((2,), (0.0, 0.0)),),
    )


def build_demo():
    prefixes = ("识", "语", "数学", "代数", "线性", "仿射")
    bias_address = KnowledgeAddress(prefixes + ("偏置",))
    scale_address = KnowledgeAddress(prefixes + ("缩放",))
    admission = KnowledgeAdmission(True, True, True, True)
    library = KnowledgeLibrary()
    for depth in range(1, 7):
        address = KnowledgeAddress(prefixes[:depth])
        library.define_parent(address, f"定义：{address.key}")
    library.add(
        KnowledgeEntry(bias_address, "仿射变换中的偏置项", ParameterBuffer((2,), (0.4, -0.2))),
        admission,
    )
    library.add(
        KnowledgeEntry(scale_address, "仿射变换中的缩放项", ParameterBuffer((2,), (0.2, 0.6))),
        admission,
    )

    hierarchy = ExpertHierarchy()
    hierarchy.add_root(_expert("L1"))
    for level in range(2, 7):
        hierarchy.add_child(f"L{level - 1}", _expert(f"L{level}"))
    hierarchy.add_child("L6", _expert("L7A"))
    hierarchy.add_child("L6", _expert("L7B"))
    hierarchy.validate_complete()

    bindings = BindingTable()
    bindings.bind("L7A", bias_address)
    bindings.bind("L7B", scale_address)
    return hierarchy, bindings, library


def run_demo(output_directory: Path) -> dict:
    hierarchy, bindings, library = build_demo()
    result = NativeMoeEngine().forward(
        hierarchy=hierarchy,
        bindings=bindings,
        library=library,
        inputs=(1.0, -1.0),
        seats=(1, 1, 1, 1, 1, 1, 2),
        aggregate=mean_axes,
    )
    checks = {
        "weights_sum_to_one": math.isclose(
            math.fsum(item.weight for item in result.selected), 1.0, abs_tol=1e-12
        ),
        "expected_additive_v0_output": all(
            math.isclose(actual, expected, abs_tol=1e-12)
            for actual, expected in zip(result.output, (1.075, -0.95), strict=True)
        ),
        "all_expert_slices_within_cap": all(
            item.actual_parameters <= EXPERT_PARAMETER_LIMIT for item in result.selected
        ),
        "all_knowledge_entries_within_cap": all(
            use.actual_parameters <= KNOWLEDGE_PARAMETER_LIMIT for use in result.knowledge_usage
        ),
        "knowledge_changed_the_result": result.output != (1.0, -1.0),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    document = {
        "status": status,
        "prototype": "native_parameter_slice_additive_v0",
        "composition_boundary": (
            "additive_v0 is a replaceable executable test composition, not a formula mandated "
            "by the original library rules"
        ),
        "input": [1.0, -1.0],
        "output": list(result.output),
        "selected": [
            {
                "level": item.level,
                "name": item.name,
                "score": item.score,
                "weight": item.weight,
                "actual_parameters": item.actual_parameters,
            }
            for item in result.selected
        ],
        "knowledge_usage": [
            {
                "expert": use.expert_name,
                "address": use.address.key,
                "actual_parameters": use.actual_parameters,
                "buffer_identity": use.buffer_identity,
            }
            for use in result.knowledge_usage
        ],
        "knowledge_graph": library.graph(),
        "checks": checks,
        "not_yet_claimed": [
            "real large-tensor execution",
            "persistent parameter storage",
            "gradient backpropagation",
            "knowledge pretraining",
            "expert posttraining",
            "production performance or memory results",
        ],
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    destination = output_directory / "result.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.replace(destination)
    return {
        "status": status,
        "selected_experts": len(result.selected),
        "unique_knowledge_entries": len(result.unique_knowledge_addresses),
        "expert_parameter_limit": EXPERT_PARAMETER_LIMIT,
        "knowledge_parameter_limit": KNOWLEDGE_PARAMETER_LIMIT,
        "output": list(result.output),
        "result_path": str(destination),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(run_demo(arguments.output), ensure_ascii=False, indent=2))
