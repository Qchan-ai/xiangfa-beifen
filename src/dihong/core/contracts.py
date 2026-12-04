"""Current unified compute-package and versioned-knowledge contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


MAX_PACKAGE_PARAMETERS = 4_000_000
MAX_KNOWLEDGE_PARAMETERS = 1_000_000


def actual_parameter_count(value: Any) -> int:
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, Mapping):
        return sum(actual_parameter_count(item) for item in value.values())
    if isinstance(value, Sequence):
        return sum(actual_parameter_count(item) for item in value)
    raise ContractError(f"unsupported parameter payload type: {type(value).__name__}")


class ContractError(ValueError):
    pass


class KnowledgeVersionError(ContractError):
    pass


class KnowledgeApplicabilityError(ContractError):
    pass


@dataclass(frozen=True)
class KnowledgeRef:
    knowledge_id: str
    version: str
    applicable_to: str
    status: str = "active"
    supersedes: str = ""
    cap_exception: str = ""

    def __post_init__(self) -> None:
        if not all((self.knowledge_id, self.version, self.applicable_to)):
            raise ContractError("knowledge refs require id, version, and applicability")


@dataclass(frozen=True)
class KnowledgeActivation:
    ref: KnowledgeRef
    parameters: tuple[float, ...]
    step: int

    @property
    def evidence(self) -> str:
        return f"evidence://{self.ref.knowledge_id}/{self.ref.version}/step/{self.step}"


class KnowledgeCatalog:
    """Version truth and applicability live outside pure parameter payloads."""

    def __init__(self) -> None:
        self._parameters: dict[tuple[str, str], tuple[float, ...]] = {}
        self._states: dict[tuple[str, str], str] = {}
        self._latest: dict[str, str] = {}

    def register(self, ref: KnowledgeRef, parameters: tuple[float, ...]) -> None:
        key = (ref.knowledge_id, ref.version)
        values = tuple(float(value) for value in parameters)
        if not values or any(not math.isfinite(value) for value in values):
            raise ContractError("knowledge parameters must be non-empty and finite")
        if len(values) > MAX_KNOWLEDGE_PARAMETERS and not ref.cap_exception:
            raise ContractError("knowledge above the 1M soft cap needs an explicit natural-structure exception")
        if key in self._parameters or ref.status != "active":
            raise ContractError("knowledge version is duplicate or not active on registration")
        previous_key = (ref.knowledge_id, ref.supersedes)
        latest = self._latest.get(ref.knowledge_id)
        if ref.supersedes:
            if previous_key not in self._parameters or latest != ref.supersedes:
                raise ContractError("a new knowledge version must supersede the current version")
        elif latest is not None:
            raise ContractError("a newer knowledge version must declare its supersession")
        self._parameters[key] = values
        self._states[key] = "active"
        if ref.supersedes:
            self._states[previous_key] = "superseded"
        self._latest[ref.knowledge_id] = ref.version

    def activate(
        self, ref: KnowledgeRef, input_state: Mapping[str, Any], step: int
    ) -> KnowledgeActivation:
        if input_state.get("domain") != ref.applicable_to:
            raise KnowledgeApplicabilityError(
                f"knowledge {ref.knowledge_id}@{ref.version} is not applicable to this domain"
            )
        key = (ref.knowledge_id, ref.version)
        if (
            key not in self._parameters
            or self._states.get(key) != "active"
            or self._latest.get(ref.knowledge_id) != ref.version
        ):
            raise KnowledgeVersionError("knowledge version requires package and agenda recheck")
        return KnowledgeActivation(ref, self._parameters[key], step)

    def current_version(self, knowledge_id: str) -> str:
        try:
            return self._latest[knowledge_id]
        except KeyError as exc:
            raise ContractError(f"unknown knowledge id: {knowledge_id}") from exc

    def version_vector(self) -> dict[str, str]:
        return dict(sorted(self._latest.items()))


@dataclass(frozen=True)
class PackageContract:
    package_id: str
    version: str
    operator: str
    output_kind: str
    output_target: str
    combine: str
    input_state: str = "hidden"
    context_ref: str = ""
    position: str = ""
    weight_by: str = ""
    dispatch: str = "call"
    time: str = "event"
    async_mode: str = "sync"
    capacity: str = "buffer"
    rng: str = "deterministic"
    replay: bool = True
    knowledge_refs: tuple[KnowledgeRef, ...] = field(default_factory=tuple)
    depends_on: tuple[str, ...] = field(default_factory=tuple)
    cascade_invalidate: str = "needs_recheck"
    writes: str = "R"
    write_scope: str = ""
    base_version: int = 0
    depth: int = 1
    quality_gates: tuple[str, ...] = field(default_factory=tuple)
    fail: str = "reject"
    recover_ref: str = ""
    compute_owner: str = ""
    agenda_owner: str = ""
    valid_when: tuple[str, ...] = field(default_factory=tuple)
    cap_exception: str = ""
    online_mutable: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not all((self.package_id, self.version, self.operator, self.output_kind, self.output_target)):
            raise ContractError("package identity, operator, output kind, and target are required")
        if self.output_kind not in {"delta", "conclusion", "evidence", "artifact", "action"}:
            raise ContractError("unsupported output kind")
        if self.output_kind == "delta":
            if self.combine == "weighted_residual" and (not self.position or not self.weight_by):
                raise ContractError("weighted residual deltas require position and weight_by")
        elif self.combine == "weighted_residual":
            raise ContractError("structured outputs cannot be disguised as neural deltas")
        if self.writes not in {"R", "W", "RW"}:
            raise ContractError("writes must be R, W, or RW")
        if self.writes in {"W", "RW"} and (not self.write_scope or not self.agenda_owner):
            raise ContractError("write packages require write_scope and a responsible agenda owner")
        if self.depth <= 0 or not self.quality_gates or "task_oracle" not in self.quality_gates:
            raise ContractError("every package requires positive depth and a task oracle quality gate")
        reference_keys = {(ref.knowledge_id, ref.version) for ref in self.knowledge_refs}
        if len(reference_keys) != len(self.knowledge_refs):
            raise ContractError("package knowledge references must be unique")
        object.__setattr__(self, "knowledge_refs", tuple(self.knowledge_refs))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "quality_gates", tuple(self.quality_gates))
        object.__setattr__(self, "online_mutable", tuple(self.online_mutable))


@dataclass
class Package:
    contract: PackageContract
    parameters: dict[str, Any]

    def __post_init__(self) -> None:
        if actual_parameter_count(self.parameters) > MAX_PACKAGE_PARAMETERS and not self.contract.cap_exception:
            raise ContractError("package above the 4M soft cap needs an explicit natural-structure exception")

    @property
    def parameter_count(self) -> int:
        return actual_parameter_count(self.parameters)


@dataclass
class PackageResult:
    package_id: str
    package_version: str
    output_kind: str
    value: Any
    state: Any
    evidence: tuple[str, ...]
    knowledge_usage: tuple[KnowledgeActivation, ...]
    metrics: dict[str, Any]
    status: str = "active"
    invalidation_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "package_version": self.package_version,
            "output_kind": self.output_kind,
            "value": self.value,
            "state": self.state,
            "evidence": list(self.evidence),
            "knowledge_usage": [
                {
                    "knowledge_id": use.ref.knowledge_id,
                    "version": use.ref.version,
                    "step": use.step,
                    "evidence": use.evidence,
                    "parameters": list(use.parameters),
                }
                for use in self.knowledge_usage
            ],
            "metrics": self.metrics,
            "status": self.status,
            "invalidation_reason": self.invalidation_reason,
        }
