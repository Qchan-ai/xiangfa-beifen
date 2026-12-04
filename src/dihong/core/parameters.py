"""Lazy parameter graphs and a byte-budgeted shared residency pool.

The graphs contain addresses and metadata, not resident parameter values.  A
meeting loads a value only after selecting an experience or recalling knowledge.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Callable


class ParameterError(ValueError):
    pass


class BudgetError(ParameterError):
    pass


@dataclass(frozen=True)
class TensorRef:
    parameter_id: str
    kind: str
    module: str
    byte_size: int
    shape: tuple[int, ...] = ()
    dtype: str = "unknown"
    version: str = "v1"
    address: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"experience", "knowledge"}:
            raise ParameterError("parameter kind must be experience or knowledge")
        if not all((self.parameter_id, self.module, self.dtype, self.version, self.address)):
            raise ParameterError("parameter identity, module, dtype, version and address are required")
        if isinstance(self.byte_size, bool) or not isinstance(self.byte_size, int) or self.byte_size <= 0:
            raise ParameterError("parameter byte_size must be a positive integer")
        object.__setattr__(self, "shape", tuple(self.shape))
        if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in self.shape):
            raise ParameterError("tensor dimensions must be non-negative integers")

    @property
    def key(self) -> str:
        return f"{self.parameter_id}@{self.version}"


@dataclass(frozen=True)
class _GraphRecord:
    ref: TensorRef
    loader: Callable[[], Any]


class ParameterGraph:
    """A hot, shared index; loading a graph never loads its parameter bodies."""

    def __init__(self, kind: str, *, candidates_per_module: int = 256) -> None:
        if kind not in {"experience", "knowledge"}:
            raise ParameterError("graph kind must be experience or knowledge")
        if candidates_per_module <= 0:
            raise ParameterError("candidates_per_module must be positive")
        self.kind = kind
        self.candidates_per_module = candidates_per_module
        self._records: dict[str, _GraphRecord] = {}
        self._current: dict[str, str] = {}
        self._graph_version = 0
        self._lock = threading.RLock()

    def _validate(self, ref: TensorRef, loader: Callable[[], Any]) -> None:
        if ref.kind != self.kind or not callable(loader):
            raise ParameterError("parameter graph kind or loader differs")

    def _check_module_capacity(self, ref: TensorRef) -> None:
        if self.kind != "experience":
            return
        module_count = sum(
            record.ref.module == ref.module and record.ref.parameter_id != ref.parameter_id
            for record in (self._records[key] for key in self._current.values())
        )
        if module_count >= self.candidates_per_module:
            raise ParameterError(
                f"experience module {ref.module} already has {self.candidates_per_module} candidates"
            )

    def register(self, ref: TensorRef, loader: Callable[[], Any]) -> TensorRef:
        self._validate(ref, loader)
        with self._lock:
            if ref.key in self._records or ref.parameter_id in self._current:
                raise ParameterError("a current parameter identity must be changed through update()")
            self._check_module_capacity(ref)
            self._records[ref.key] = _GraphRecord(ref, loader)
            self._current[ref.parameter_id] = ref.key
            self._graph_version += 1
        return ref

    def update(self, ref: TensorRef, loader: Callable[[], Any]) -> TensorRef:
        """Publish one new immutable version without disturbing old exact references."""

        self._validate(ref, loader)
        with self._lock:
            current = self._current.get(ref.parameter_id)
            if current is None or current == ref.key or ref.key in self._records:
                raise ParameterError("update requires an existing identity and a fresh version")
            self._check_module_capacity(ref)
            self._records[ref.key] = _GraphRecord(ref, loader)
            self._current[ref.parameter_id] = ref.key
            self._graph_version += 1
        return ref

    def get(self, parameter_id: str, version: str | None = None) -> TensorRef:
        with self._lock:
            key = f"{parameter_id}@{version}" if version is not None else self._current.get(parameter_id)
            if key is None or key not in self._records:
                raise ParameterError(f"unknown {self.kind} parameter: {parameter_id}")
            return self._records[key].ref

    def select(
        self, module: str, count: int, score: Callable[[TensorRef], float]
    ) -> tuple[TensorRef, ...]:
        """Score only candidates in the named module; no parameter loader runs here."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ParameterError("seat count must be a non-negative integer")
        with self._lock:
            candidates = [
                self._records[key].ref
                for key in self._current.values()
                if self._records[key].ref.module == module
            ]
        if count > len(candidates):
            raise ParameterError("seat count exceeds the named module's candidate count")
        scored = []
        for ref in candidates:
            value = float(score(ref))
            if not math.isfinite(value):
                raise ParameterError("experience scores must be finite")
            scored.append((value, ref.parameter_id, ref))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in scored[:count])

    def load(self, ref: TensorRef) -> Any:
        with self._lock:
            try:
                loader = self._records[ref.key].loader
            except KeyError as error:
                raise ParameterError(f"unknown exact parameter reference: {ref.key}") from error
        return loader()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            modules: dict[str, int] = {}
            for key in self._current.values():
                module = self._records[key].ref.module
                modules[module] = modules.get(module, 0) + 1
            return {
                "kind": self.kind,
                "graph_version": self._graph_version,
                "current_parameters": len(self._current),
                "retained_versions": len(self._records),
                "modules": dict(sorted(modules.items())),
            }


@dataclass(frozen=True)
class ParameterBudget:
    total_bytes: int
    experience_limit_bytes: int = field(init=False)
    knowledge_limit_bytes: int = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.total_bytes, bool) or not isinstance(self.total_bytes, int) or self.total_bytes <= 0:
            raise BudgetError("total parameter budget must be a positive integer number of bytes")
        object.__setattr__(self, "experience_limit_bytes", self.total_bytes * 2 // 5)
        object.__setattr__(self, "knowledge_limit_bytes", self.total_bytes * 3 // 5)

    def limit(self, kind: str) -> int:
        if kind == "experience":
            return self.experience_limit_bytes
        if kind == "knowledge":
            return self.knowledge_limit_bytes
        raise BudgetError("unknown parameter budget kind")


@dataclass
class ResidentLease:
    ref: TensorRef
    value: Any
    meeting_id: str
    seat_id: str
    generation: int
    active: bool = True

    @property
    def key(self) -> str:
        return self.ref.key

    @property
    def pool_key(self) -> str:
        return f"{self.ref.kind}:{self.ref.key}"


@dataclass
class _ResidentEntry:
    ref: TensorRef
    value: Any
    generation: int
    references: dict[tuple[str, str], int] = field(default_factory=dict)
    pinned: bool = False


class SharedParameterPool:
    """One shared object per exact parameter version, with independent 4:6 byte caps."""

    def __init__(self, budget: ParameterBudget) -> None:
        self.budget = budget
        self._resident: dict[str, _ResidentEntry] = {}
        self._evicted: set[str] = set()
        self._generation = 0
        self._loads = 0
        self._hits = 0
        self._evictions = 0
        self._reacquire_after_eviction = 0
        self._lock = threading.RLock()

    def used_bytes(self, kind: str) -> int:
        self.budget.limit(kind)
        with self._lock:
            return sum(entry.ref.byte_size for entry in self._resident.values() if entry.ref.kind == kind)

    def acquire(
        self,
        graph: ParameterGraph,
        parameter_id: str,
        *,
        meeting_id: str,
        seat_id: str,
        version: str | None = None,
        pin: bool = False,
    ) -> ResidentLease:
        if not meeting_id or not seat_id:
            raise ParameterError("a resident lease needs meeting and seat identities")
        ref = graph.get(parameter_id, version)
        pool_key = f"{ref.kind}:{ref.key}"
        reference = (meeting_id, seat_id)
        with self._lock:
            entry = self._resident.get(pool_key)
            if entry is not None:
                entry.references[reference] = entry.references.get(reference, 0) + 1
                entry.pinned = entry.pinned or pin
                self._hits += 1
                return ResidentLease(ref, entry.value, meeting_id, seat_id, entry.generation)
            used = self.used_bytes(ref.kind)
            limit = self.budget.limit(ref.kind)
            if used + ref.byte_size > limit:
                raise BudgetError(
                    f"{ref.kind} admission would exceed its independent byte cap: "
                    f"{used}+{ref.byte_size}>{limit}"
                )
            # No resident or load counters change until the real loader succeeds.
            value = graph.load(ref)
            self._generation += 1
            entry = _ResidentEntry(ref, value, self._generation, {reference: 1}, pin)
            self._resident[pool_key] = entry
            self._loads += 1
            if pool_key in self._evicted:
                self._evicted.remove(pool_key)
                self._reacquire_after_eviction += 1
            return ResidentLease(ref, value, meeting_id, seat_id, entry.generation)

    def _entry_for(self, lease: ResidentLease) -> _ResidentEntry:
        entry = self._resident.get(lease.pool_key)
        if entry is None or entry.generation != lease.generation:
            raise ParameterError("stale resident lease")
        return entry

    def release(self, lease: ResidentLease) -> None:
        with self._lock:
            if not lease.active:
                raise ParameterError("resident lease was already released")
            entry = self._entry_for(lease)
            reference = (lease.meeting_id, lease.seat_id)
            count = entry.references.get(reference, 0)
            if count <= 0:
                raise ParameterError("resident lease has no matching reference")
            if count == 1:
                del entry.references[reference]
            else:
                entry.references[reference] = count - 1
            lease.active = False
            if not entry.references and not entry.pinned:
                del self._resident[lease.pool_key]
                self._evicted.add(lease.pool_key)
                self._evictions += 1

    def pin(self, lease: ResidentLease, enabled: bool = True) -> None:
        with self._lock:
            entry = self._entry_for(lease)
            entry.pinned = bool(enabled)
            if not entry.pinned and not entry.references:
                del self._resident[lease.pool_key]
                self._evicted.add(lease.pool_key)
                self._evictions += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            resident = [
                {
                    "reference": entry.ref.key,
                    "kind": entry.ref.kind,
                    "bytes": entry.ref.byte_size,
                    "pinned": entry.pinned,
                    "references": sorted(f"{meeting}::{seat}" for meeting, seat in entry.references),
                    "generation": entry.generation,
                }
                for key, entry in sorted(self._resident.items())
            ]
            return {
                "used_bytes": {
                    "experience": self.used_bytes("experience"),
                    "knowledge": self.used_bytes("knowledge"),
                },
                "limits_bytes": {
                    "experience": self.budget.experience_limit_bytes,
                    "knowledge": self.budget.knowledge_limit_bytes,
                },
                "loads": self._loads,
                "hits": self._hits,
                "evictions": self._evictions,
                "reacquire_after_eviction": self._reacquire_after_eviction,
                "resident": resident,
            }
