from __future__ import annotations

import json
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

from .contracts import KnowledgeRef


class KnowledgeError(RuntimeError):
    pass


class KnowledgeUnavailable(KnowledgeError):
    pass


class ClaimQuotaExceeded(KnowledgeError):
    pass


def _numeric_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, dict):
        return sum(_numeric_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_numeric_count(item) for item in value)
    return 0


def _zero_numeric(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return 0.0
    if isinstance(value, dict):
        return {key: _zero_numeric(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_zero_numeric(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_zero_numeric(item) for item in value)
    return value


@dataclass(frozen=True)
class KnowledgeSlice:
    slice_id: str
    version: str
    parameters: Any
    dtype: str = "float64"
    shape: tuple[int, ...] = ()
    status: str = "active"
    supersedes: tuple[str, ...] = ()
    semantics: str = ""

    def __post_init__(self) -> None:
        if not self.slice_id.strip() or not self.version.strip():
            raise KnowledgeError("Knowledge slices require an id and version")
        if self.dtype not in {"float16", "float32", "float64"}:
            raise KnowledgeError(f"Unsupported prototype dtype: {self.dtype}")
        if self.parameter_count < 1:
            raise KnowledgeError("A knowledge parameter slice must contain numeric parameters")

    @property
    def parameter_count(self) -> int:
        return _numeric_count(self.parameters)

    @property
    def bytes_per_parameter(self) -> int:
        return {"float16": 2, "float32": 4, "float64": 8}[self.dtype]

    @property
    def raw_parameter_bytes(self) -> int:
        """Logical tensor payload only; this is not a process-memory measurement."""
        return self.parameter_count * self.bytes_per_parameter

    @property
    def serialized_bytes(self) -> int:
        return len(json.dumps(self.parameters, ensure_ascii=False).encode("utf-8"))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KnowledgeSlice":
        return cls(
            slice_id=str(data["slice_id"]),
            version=str(data["version"]),
            parameters=data["parameters"],
            dtype=str(data.get("dtype", "float64")),
            shape=tuple(int(item) for item in data.get("shape", [])),
            status=str(data.get("status", "active")),
            supersedes=tuple(str(item) for item in data.get("supersedes", [])),
            semantics=str(data.get("semantics", "")),
        )


@dataclass
class _ActiveEntry:
    knowledge: KnowledgeSlice
    parameters: Any
    loaded_sequence: int
    last_used_sequence: int
    last_used_monotonic: float
    leases: int = 0
    use_count: int = 0
    ever_used: bool = False
    claimants: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)


class KnowledgeLease(AbstractContextManager["KnowledgeLease"]):
    def __init__(
        self,
        pool: "KnowledgePool",
        key: tuple[str, str],
        meeting_id: str,
        expert_id: str,
        ablate: bool,
    ) -> None:
        self.pool = pool
        self.key = key
        self.meeting_id = meeting_id
        self.expert_id = expert_id
        self.ablate = ablate
        self._entry = pool._active[key]
        self.parameters = _zero_numeric(self._entry.parameters) if ablate else self._entry.parameters
        self._released = False

    def mark_used(self) -> None:
        if self._released:
            raise KnowledgeError("Cannot use a released knowledge lease")
        self.pool._sequence += 1
        self._entry.use_count += 1
        self._entry.ever_used = True
        self._entry.last_used_sequence = self.pool._sequence
        self._entry.last_used_monotonic = time.monotonic()

    def usage(self) -> dict[str, Any]:
        return {
            "slice_id": self.key[0],
            "version": self.key[1],
            "parameter_count": self._entry.knowledge.parameter_count,
            "raw_parameter_bytes": self._entry.knowledge.raw_parameter_bytes,
            "shared_object_id": id(self._entry.parameters),
            "ablated": self.ablate,
            "meeting_id": self.meeting_id,
            "expert_id": self.expert_id,
        }

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._released:
            return
        self._released = True
        entry = self.pool._active.get(self.key)
        if entry is None:
            raise KnowledgeError("A leased knowledge slice was illegally evicted")
        entry.leases -= 1
        claimant_key = (self.meeting_id, self.expert_id)
        claimant = entry.claimants.get(claimant_key)
        if claimant is None:
            raise KnowledgeError("Knowledge lease accounting lost its claimant")
        claimant["lease_count"] -= 1
        if claimant["lease_count"] == 0:
            entry.claimants.pop(claimant_key)
            self.pool._claims.pop((self.meeting_id, self.expert_id, self.key[0], self.key[1]), None)


class KnowledgePool:
    """A logical shared parameter pool with real object reuse and deterministic accounting."""

    def __init__(
        self,
        active_budget_bytes: int | None = None,
        per_expert_claim_parameters: int | None = None,
        protection_window_s: float = 0.0,
        allow_ablation: bool = False,
    ) -> None:
        self.active_budget_bytes = active_budget_bytes
        self.per_expert_claim_parameters = per_expert_claim_parameters
        self.protection_window_s = max(0.0, protection_window_s)
        self.allow_ablation = allow_ablation
        self._registry: dict[tuple[str, str], KnowledgeSlice] = {}
        self._active: dict[tuple[str, str], _ActiveEntry] = {}
        self._claims: dict[tuple[str, str, str, str], int] = {}
        self._superseded: set[tuple[str, str]] = set()
        self._sequence = 0
        self.load_count = 0
        self.hit_count = 0
        self.eviction_count = 0
        self.load_bytes = 0
        self.evicted_bytes = 0

    def register(self, knowledge: KnowledgeSlice) -> None:
        key = (knowledge.slice_id, knowledge.version)
        if key in self._registry:
            raise KnowledgeError(f"Duplicate knowledge version: {key}")
        self._registry[key] = knowledge
        for previous_version in knowledge.supersedes:
            self._superseded.add((knowledge.slice_id, previous_version))

    @property
    def active_raw_bytes(self) -> int:
        return sum(entry.knowledge.raw_parameter_bytes for entry in self._active.values())

    def activate(
        self,
        ref: KnowledgeRef,
        meeting_id: str,
        expert_id: str,
        ablate: bool = False,
    ) -> KnowledgeLease:
        if ablate and not self.allow_ablation:
            raise KnowledgeError("Ablation is restricted to explicit test harnesses")
        key = (ref.slice_id, ref.version)
        knowledge = self._registry.get(key)
        if knowledge is None or knowledge.status != "active" or key in self._superseded:
            raise KnowledgeUnavailable(f"Inactive, superseded or unknown knowledge version: {key}")

        if key not in self._active:
            if self.active_budget_bytes is not None:
                if knowledge.raw_parameter_bytes > self.active_budget_bytes:
                    raise KnowledgeUnavailable("Knowledge slice is larger than the active pool budget")
                self._make_room(knowledge.raw_parameter_bytes)
            self._sequence += 1
            self._active[key] = _ActiveEntry(
                knowledge=knowledge,
                parameters=knowledge.parameters,
                loaded_sequence=self._sequence,
                last_used_sequence=self._sequence,
                last_used_monotonic=time.monotonic(),
            )
            self.load_count += 1
            self.load_bytes += knowledge.raw_parameter_bytes
        else:
            self.hit_count += 1

        claim_key = (meeting_id, expert_id, key[0], key[1])
        if self.per_expert_claim_parameters is not None and claim_key not in self._claims:
            current = sum(
                amount for existing_key, amount in self._claims.items()
                if existing_key[:2] == (meeting_id, expert_id)
            )
            if current + knowledge.parameter_count > self.per_expert_claim_parameters:
                raise ClaimQuotaExceeded("The expert's shared-pool claim quota would be exceeded")
            self._claims[claim_key] = knowledge.parameter_count

        entry = self._active[key]
        entry.leases += 1
        claimant_key = (meeting_id, expert_id)
        claimant = entry.claimants.get(claimant_key)
        if claimant is None:
            entry.claimants[claimant_key] = {
                "parameter_count": knowledge.parameter_count,
                "lease_count": 1,
            }
        else:
            claimant["lease_count"] += 1
        return KnowledgeLease(self, key, meeting_id, expert_id, ablate)

    def _make_room(self, incoming_bytes: int) -> None:
        assert self.active_budget_bytes is not None
        while self.active_raw_bytes + incoming_bytes > self.active_budget_bytes:
            now = time.monotonic()
            candidates = [
                (key, entry) for key, entry in self._active.items()
                if entry.leases == 0
                and now - entry.last_used_monotonic >= self.protection_window_s
            ]
            if not candidates:
                raise KnowledgeUnavailable("No reclaimable knowledge slice: active leases or protection windows remain")
            # Claims deliberately do not participate. Never-used entries go first, then oldest use.
            candidates.sort(key=lambda item: (item[1].ever_used, item[1].last_used_sequence))
            key, entry = candidates[0]
            self.evicted_bytes += entry.knowledge.raw_parameter_bytes
            self.eviction_count += 1
            del self._active[key]

    def is_active(self, slice_id: str, version: str) -> bool:
        return (slice_id, version) in self._active

    def stats(self) -> dict[str, Any]:
        return {
            "active_slices": len(self._active),
            "active_raw_parameter_bytes": self.active_raw_bytes,
            "load_count": self.load_count,
            "hit_count": self.hit_count,
            "eviction_count": self.eviction_count,
            "load_raw_parameter_bytes": self.load_bytes,
            "evicted_raw_parameter_bytes": self.evicted_bytes,
            "note": "Raw parameter accounting excludes Python, JSON, alignment, allocator and runtime overhead.",
        }

    def snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "slice_id": key[0],
                "version": key[1],
                "leases": entry.leases,
                "use_count": entry.use_count,
                "ever_used": entry.ever_used,
                "claimants": len(entry.claimants),
                "shared_object_id": id(entry.parameters),
            }
            for key, entry in sorted(self._active.items())
        ]
