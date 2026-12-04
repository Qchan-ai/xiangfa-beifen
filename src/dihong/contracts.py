from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


OUTPUT_KINDS = {"delta", "conclusion", "evidence", "artifact", "action"}
COMBINE_MODES = {"weighted_residual", "replace", "append", "candidate_only", "external_execute"}


class ContractError(ValueError):
    """An expert cannot be registered because its execution contract is incomplete."""


@dataclass(frozen=True)
class KnowledgeRef:
    slice_id: str
    version: str
    required: bool = True

    def __post_init__(self) -> None:
        if not self.slice_id.strip() or not self.version.strip():
            raise ContractError("Knowledge references require a non-empty id and version")


@dataclass(frozen=True)
class RecallContract:
    refs: tuple[KnowledgeRef, ...] = ()
    status: str = "active"
    supersedes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpertContract:
    expert_id: str
    capability: str
    version: str
    input_kind: str
    output_kind: str
    output_target: str
    combine: str = "replace"
    position: str | None = None
    weight_by: str | None = None
    dispatch: str = "call"
    time: str = "step"
    async_mode: str = "sync"
    capacity: str = "dropless"
    recall: RecallContract = field(default_factory=RecallContract)
    rng: str = "deterministic"
    replay: bool = True
    writes: tuple[str, ...] = ()
    write_scope: str | None = None
    depth: int = 1
    valid_when: str = "always"
    fail: str = "stop"

    def __post_init__(self) -> None:
        for field_name in ("expert_id", "capability", "version", "input_kind", "output_target"):
            if not getattr(self, field_name).strip():
                raise ContractError(f"{field_name} must not be empty")
        if self.output_kind not in OUTPUT_KINDS:
            raise ContractError(f"Unsupported output_kind: {self.output_kind}")
        if self.combine not in COMBINE_MODES:
            raise ContractError(f"Unsupported combine mode: {self.combine}")
        if self.combine == "weighted_residual" and (not self.position or not self.weight_by):
            raise ContractError("weighted_residual requires position and weight_by")
        if self.output_kind == "action" and not self.writes:
            raise ContractError("An action expert must declare its writes")
        if self.writes and not self.write_scope:
            raise ContractError("Writes require an explicit write_scope")
        if self.depth < 1:
            raise ContractError("depth must be at least one")


@dataclass(frozen=True)
class AgendaNode:
    node_id: str
    capability: str
    inputs: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    gates: tuple[str, ...] = ("non_empty",)
    depth: int | None = None
    required: bool = True

    def __post_init__(self) -> None:
        if not self.node_id.strip() or not self.capability.strip():
            raise ContractError("Agenda nodes require a node_id and capability")
        if self.depth is not None and self.depth < 1:
            raise ContractError("Agenda depth must be at least one")


@dataclass
class ExpertResult:
    expert_id: str
    expert_version: str
    output_kind: str
    value: Any
    evidence: list[dict[str, Any]]
    knowledge_usage: list[dict[str, Any]]
    depends_on: tuple[str, ...]
    metrics: dict[str, Any]
    status: str = "active"
    invalidation_reason: str | None = None


@dataclass(frozen=True)
class ExpertContext:
    meeting_id: str
    node_id: str
    depth: int
    ablate: bool = False
