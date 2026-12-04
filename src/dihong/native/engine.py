"""Generic FFN/MoE operators over immutable parameter slices."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from dihong.native.library import BindingTable, KnowledgeLibrary
from dihong.native.specs import (
    ContractError,
    ExpertHierarchy,
    ExpertSlice,
    KnowledgeAddress,
)

AxisAggregator = Callable[[ExpertSlice], Sequence[float]]


@dataclass(frozen=True)
class SelectedExpert:
    level: int
    name: str
    score: float
    weight: float
    actual_parameters: int


@dataclass(frozen=True)
class KnowledgeUse:
    expert_name: str
    address: KnowledgeAddress
    actual_parameters: int
    buffer_identity: int


@dataclass(frozen=True)
class ForwardResult:
    output: tuple[float, ...]
    selected: tuple[SelectedExpert, ...]
    knowledge_usage: tuple[KnowledgeUse, ...]

    @property
    def unique_knowledge_addresses(self) -> tuple[KnowledgeAddress, ...]:
        return tuple(sorted({use.address for use in self.knowledge_usage}))


def _finite_vector(values: Sequence[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    if not vector or any(not math.isfinite(value) for value in vector):
        raise ContractError("input and routing vectors must be non-empty and finite")
    return vector


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ContractError("input and direct-axis dimensions differ")
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _matvec(expert: ExpertSlice, matrix: str, inputs: Sequence[float]) -> list[float]:
    parameters = getattr(expert, matrix)
    rows, columns = parameters.shape
    if columns != len(inputs):
        raise ContractError(f"{matrix} input dimension differs from the hidden state")
    return [
        math.fsum(
            parameters.values[row * columns + column] * inputs[column]
            for column in range(columns)
        )
        for row in range(rows)
    ]


def _silu(value: float) -> float:
    if value >= 0.0:
        return value / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return value * exponential / (1.0 + exponential)


def ffn_displacement(expert: ExpertSlice, inputs: Sequence[float]) -> tuple[float, ...]:
    """down(SiLU(gate(x)) * up(x)); common code for every bare FFN slice."""

    vector = _finite_vector(inputs)
    gate = _matvec(expert, "gate", vector)
    up = _matvec(expert, "up", vector)
    activated = [
        _silu(gate_value) * up_value
        for gate_value, up_value in zip(gate, up, strict=True)
    ]
    down_inputs = activated
    parameters = expert.down
    rows, columns = parameters.shape
    return tuple(
        math.fsum(
            parameters.values[row * columns + column] * down_inputs[column]
            for column in range(columns)
        )
        for row in range(rows)
    )


def mean_axes(expert: ExpertSlice) -> tuple[float, ...]:
    """One explicit aggregator for tests; the source rules leave aggregation open."""

    return tuple(
        math.fsum(axis.values[index] for axis in expert.direct_axes) / len(expert.direct_axes)
        for index in range(expert.hidden)
    )


class NativeMoeEngine:
    """Hierarchical selection + parallelizable expert math + global weighted residual."""

    def forward(
        self,
        hierarchy: ExpertHierarchy,
        bindings: BindingTable,
        library: KnowledgeLibrary,
        inputs: Sequence[float],
        seats: Sequence[int],
        aggregate: AxisAggregator,
        noise: Mapping[str, float] | None = None,
    ) -> ForwardResult:
        hierarchy.validate_complete()
        vector = _finite_vector(inputs)
        seat_plan = tuple(seats)
        if len(seat_plan) != 7 or any(
            not isinstance(seat, int) or isinstance(seat, bool) or seat < 0 for seat in seat_plan
        ):
            raise ContractError("seats must contain seven non-negative integers")
        supplied_noise = dict(noise or {})
        if any(not math.isfinite(float(value)) for value in supplied_noise.values()):
            raise ContractError("routing noise must be finite")

        candidates = hierarchy.roots()
        selected_scores: list[tuple[int, str, float]] = []
        for level, seat_limit in enumerate(seat_plan, start=1):
            if not candidates or seat_limit == 0:
                break
            scores: dict[str, float] = {}
            for name in candidates:
                expert = hierarchy.get(name)
                representative = _finite_vector(aggregate(expert))
                scores[name] = _dot(vector, representative) + float(supplied_noise.get(name, 0.0))
            ranked = sorted(scores, key=lambda name: (-scores[name], name))
            chosen = ranked[: min(seat_limit, len(ranked))]
            selected_scores.extend((level, name, scores[name]) for name in chosen)
            candidates = hierarchy.children_of(chosen)

        if not selected_scores:
            raise ContractError("routing selected no experts")
        maximum = max(score for _, _, score in selected_scores)
        exponentials = [math.exp(score - maximum) for _, _, score in selected_scores]
        normalizer = math.fsum(exponentials)
        weights = [value / normalizer for value in exponentials]

        output = [0.0] * len(vector)
        selected: list[SelectedExpert] = []
        knowledge_usage: list[KnowledgeUse] = []
        for (level, name, score), weight in zip(selected_scores, weights, strict=True):
            expert = hierarchy.get(name)
            displacement = list(ffn_displacement(expert, vector))
            entries = bindings.resolve(name, library)
            for entry in entries:
                if entry.parameters.shape != (expert.hidden,):
                    raise ContractError(
                        f"knowledge {entry.address.key} cannot compose with expert {name}: "
                        "the additive_v0 test operator requires one hidden-sized vector"
                    )
                for index, value in enumerate(entry.parameters.values):
                    displacement[index] += value
                knowledge_usage.append(
                    KnowledgeUse(
                        expert_name=name,
                        address=entry.address,
                        actual_parameters=entry.parameters.parameter_count,
                        buffer_identity=id(entry.parameters),
                    )
                )
            for index in range(len(output)):
                output[index] += weight * displacement[index]
            selected.append(
                SelectedExpert(
                    level=level,
                    name=name,
                    score=score,
                    weight=weight,
                    actual_parameters=expert.parameter_count,
                )
            )
        return ForwardResult(
            output=tuple(vector[index] + output[index] for index in range(len(vector))),
            selected=tuple(selected),
            knowledge_usage=tuple(knowledge_usage),
        )
