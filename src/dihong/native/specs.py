"""Native parameter-slice contracts; no expert-specific executable classes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import Iterable

EXPERT_PARAMETER_LIMIT = 4_000_000
KNOWLEDGE_PARAMETER_LIMIT = 1_000_000
SEMANTIC_LEVELS = 7


class ContractError(ValueError):
    """A native parameter, knowledge, or hierarchy contract was violated."""


def check_parameter_limit(count: int, limit: int, kind: str) -> None:
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ContractError(f"{kind} parameter count must be a non-negative integer")
    if count > limit:
        raise ContractError(f"{kind} actual parameters {count} exceed the {limit} cap")


@dataclass(frozen=True)
class ParameterBuffer:
    shape: tuple[int, ...]
    values: tuple[float, ...]
    dtype: str = "float64"

    def __post_init__(self) -> None:
        shape = tuple(self.shape)
        values = tuple(float(value) for value in self.values)
        if not shape or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape):
            raise ContractError("parameter shape must contain non-negative integers")
        if prod(shape) != len(values):
            raise ContractError("parameter shape does not match actual value count")
        if self.dtype not in {"float32", "float64"}:
            raise ContractError("only declared float32/float64 buffers are supported")
        if any(value != value or value in {float("inf"), float("-inf")} for value in values):
            raise ContractError("parameters must be finite")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "values", values)

    @property
    def parameter_count(self) -> int:
        return len(self.values)


@dataclass(frozen=True, order=True)
class KnowledgeAddress:
    parts: tuple[str, ...]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        if not 1 <= len(parts) <= SEMANTIC_LEVELS:
            raise ContractError("knowledge addresses contain one to seven levels")
        if any(not isinstance(part, str) or not part.strip() or "/" in part for part in parts):
            raise ContractError("every semantic address segment must be non-empty and slash-free")
        object.__setattr__(self, "parts", parts)

    @property
    def key(self) -> str:
        return "/".join(self.parts)

    @property
    def is_leaf(self) -> bool:
        return len(self.parts) == SEMANTIC_LEVELS

    def ancestors(self) -> tuple["KnowledgeAddress", ...]:
        return tuple(KnowledgeAddress(self.parts[:depth]) for depth in range(1, len(self.parts)))

    def is_prefix_of(self, other: "KnowledgeAddress") -> bool:
        return other.parts[: len(self.parts)] == self.parts


@dataclass(frozen=True)
class KnowledgeAdmission:
    independently_definable: bool
    only_answers_what: bool
    independently_callable: bool
    independently_replaceable: bool

    @property
    def accepted(self) -> bool:
        return all(
            (
                self.independently_definable,
                self.only_answers_what,
                self.independently_callable,
                self.independently_replaceable,
            )
        )


@dataclass(frozen=True)
class KnowledgeEntry:
    """Pure knowledge: address + what + parameters. Runtime state lives elsewhere."""

    address: KnowledgeAddress
    what: str
    parameters: ParameterBuffer

    def __post_init__(self) -> None:
        if not self.address.is_leaf:
            raise ContractError("callable knowledge entries must have a full seven-level address")
        if not isinstance(self.what, str) or not self.what.strip():
            raise ContractError("knowledge must state what it is")
        check_parameter_limit(
            self.parameters.parameter_count, KNOWLEDGE_PARAMETER_LIMIT, "knowledge"
        )


@dataclass(frozen=True)
class ExpertSlice:
    """Bare FFN data plus direct knowledge axes; computation belongs to generic operators."""

    name: str
    hidden: int
    intermediate: int
    gate: ParameterBuffer
    up: ParameterBuffer
    down: ParameterBuffer
    direct_axes: tuple[ParameterBuffer, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractError("expert name must be globally unique and non-empty")
        if self.hidden <= 0 or self.intermediate <= 0:
            raise ContractError("expert hidden/intermediate dimensions must be positive")
        expected = {
            "gate": (self.intermediate, self.hidden),
            "up": (self.intermediate, self.hidden),
            "down": (self.hidden, self.intermediate),
        }
        for field_name, shape in expected.items():
            if getattr(self, field_name).shape != shape:
                raise ContractError(f"{field_name} must have shape {shape}")
        axes = tuple(self.direct_axes)
        if not axes or any(axis.shape != (self.hidden,) for axis in axes):
            raise ContractError("direct axes must have one hidden-sized vector each")
        object.__setattr__(self, "direct_axes", axes)
        check_parameter_limit(self.parameter_count, EXPERT_PARAMETER_LIMIT, "expert")

    @property
    def parameter_count(self) -> int:
        return (
            self.gate.parameter_count
            + self.up.parameter_count
            + self.down.parameter_count
            + sum(axis.parameter_count for axis in self.direct_axes)
        )


class ExpertHierarchy:
    """Seven-level selection tree; it stores slices, not expert behavior objects."""

    def __init__(self) -> None:
        self._experts: dict[str, ExpertSlice] = {}
        self._children: dict[str, list[str]] = {}
        self._depths: dict[str, int] = {}
        self._roots: list[str] = []

    def _check_new_name(self, name: str) -> None:
        if name in self._experts:
            raise ContractError(f"duplicate global expert name: {name}")

    def add_root(self, expert: ExpertSlice) -> None:
        self._check_new_name(expert.name)
        self._experts[expert.name] = expert
        self._children[expert.name] = []
        self._depths[expert.name] = 1
        self._roots.append(expert.name)

    def add_child(self, parent: str, expert: ExpertSlice) -> None:
        if parent not in self._experts:
            raise ContractError(f"unknown parent expert: {parent}")
        if self._depths[parent] >= SEMANTIC_LEVELS:
            raise ContractError("expert hierarchy cannot exceed seven levels")
        self._check_new_name(expert.name)
        self._experts[expert.name] = expert
        self._children[expert.name] = []
        self._depths[expert.name] = self._depths[parent] + 1
        self._children[parent].append(expert.name)

    def copy_child(self, parent: str, new_name: str) -> ExpertSlice:
        """Explicit offline-style copy; routing never calls this method."""

        copied = replace(self.get(parent), name=new_name)
        self.add_child(parent, copied)
        return copied

    def get(self, name: str) -> ExpertSlice:
        try:
            return self._experts[name]
        except KeyError as exc:
            raise ContractError(f"unknown expert: {name}") from exc

    def roots(self) -> tuple[str, ...]:
        return tuple(self._roots)

    def children_of(self, names: Iterable[str]) -> tuple[str, ...]:
        children = {child for name in names for child in self._children[name]}
        return tuple(sorted(children))

    def depth(self, name: str) -> int:
        return self._depths[name]

    def expert_names(self) -> tuple[str, ...]:
        return tuple(self._experts)

    def validate_complete(self) -> None:
        if not self._roots:
            raise ContractError("hierarchy needs at least one root expert")
        for name, depth in self._depths.items():
            if depth < SEMANTIC_LEVELS and not self._children[name]:
                raise ContractError(f"non-leaf expert has no children: {name}")
            if depth == SEMANTIC_LEVELS and self._children[name]:
                raise ContractError(f"level-seven expert cannot have children: {name}")
