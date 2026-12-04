"""Shared encyclopedia parameters with measured, adaptive lifecycle policies."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from dihong.core.composition import KnowledgeEntry, KnowledgeLibrary


class PoolError(ValueError):
    pass


@dataclass
class PoolEntry:
    knowledge: KnowledgeEntry
    references: set[tuple[str, str]] = field(default_factory=set)
    reference_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    claims: dict[tuple[str, str], int] = field(default_factory=dict)
    guarantees: dict[str, int] = field(default_factory=dict)
    tiers: dict[str, str] = field(default_factory=dict)
    use_ticks: list[int] = field(default_factory=list)
    recovery_cost: float = 1.0
    queue_cost: float = 1.0
    quality_risk: float = 0.0
    quality_critical: bool = False
    usable: bool = True

    @property
    def key(self) -> tuple[str, str]:
        return self.knowledge.entry_id, self.knowledge.parameter.version

    @property
    def primary_claim(self) -> tuple[str, str] | None:
        return next(iter(self.claims), None)

    @property
    def claimed_parameters(self) -> int:
        return self.knowledge.parameter_count if self.claims else 0


@dataclass(frozen=True)
class PoolLease:
    entry_id: str
    version: str
    meeting_id: str
    experience_id: str
    knowledge: KnowledgeEntry
    reused: bool

    @property
    def key(self) -> tuple[str, str]:
        return self.entry_id, self.version


class AdaptiveKnowledgePool:
    """Knowledge identity is (entry, version); claims boost retention but never grant immunity."""

    def __init__(self, library: KnowledgeLibrary, *, capacity_parameters: int) -> None:
        if capacity_parameters <= 0:
            raise PoolError("pool capacity must be positive")
        self.library = library
        self.capacity_parameters = capacity_parameters
        self._entries: dict[tuple[str, str], PoolEntry] = {}
        self._retired: set[tuple[str, str]] = set()
        self.stats_data = {
            "hits": 0, "misses": 0, "loads": 0, "loaded_parameters": 0,
            "evictions": 0, "evicted_parameters": 0, "reacquire_after_eviction": 0,
            "version_invalidations": 0, "prefetches": 0,
        }

    @property
    def resident_parameters(self) -> int:
        return sum(entry.knowledge.parameter_count for entry in self._entries.values())

    def _reuse_probability(self, entry: PoolEntry, now: int) -> float:
        if len(entry.use_ticks) < 2:
            return 0.5 if entry.references else 0.1
        intervals = [
            later - earlier for earlier, later in zip(entry.use_ticks, entry.use_ticks[1:], strict=False)
            if later >= earlier
        ]
        if not intervals:
            return 0.1
        expected_gap = math.fsum(intervals) / len(intervals)
        elapsed = max(0, now - entry.use_ticks[-1])
        return math.exp(-elapsed / max(expected_gap, 1.0))

    def retention_score(self, key: tuple[str, str], *, now: int, pressure: float) -> float:
        if key not in self._entries:
            raise PoolError("unknown resident knowledge")
        entry = self._entries[key]
        probability = self._reuse_probability(entry, now)
        retained_benefit = probability * (entry.recovery_cost + entry.queue_cost)
        occupation = entry.knowledge.parameter_count * max(0, now - entry.use_ticks[-1]) * pressure
        claim_boost = (1.0 if entry.claims else 0.0) + math.fsum(entry.guarantees.values()) / self.capacity_parameters
        quality_cost = entry.quality_risk * entry.knowledge.parameter_count
        return retained_benefit + claim_boost - occupation - quality_cost

    def _evict_for(self, incoming: int, *, now: int) -> None:
        pressure = max(0.0, (self.resident_parameters + incoming) / self.capacity_parameters - 1.0)
        while self.resident_parameters + incoming > self.capacity_parameters:
            candidates = []
            for key, entry in self._entries.items():
                if entry.references:
                    continue
                if entry.quality_critical and entry.tiers:
                    continue
                candidates.append((
                    bool(entry.claims), self.retention_score(key, now=now, pressure=pressure), key,
                ))
            if not candidates:
                raise PoolError("capacity admission rejected; active or quality-critical knowledge cannot be evicted")
            _claimed, _score, selected = min(candidates, key=lambda item: (item[0], item[1], item[2]))
            entry = self._entries.pop(selected)
            self._retired.add(selected)
            self.stats_data["evictions"] += 1
            self.stats_data["evicted_parameters"] += entry.knowledge.parameter_count

    def acquire(
        self,
        entry_id: str,
        *,
        meeting_id: str,
        experience_id: str,
        now: int,
        tier: str = "agenda",
        recovery_cost: float = 1.0,
        queue_cost: float = 1.0,
        quality_risk: float = 0.0,
        quality_critical: bool = False,
    ) -> PoolLease:
        if tier not in {"meeting", "agenda", "immediate"}:
            raise PoolError("unknown residency tier")
        knowledge = self.library.get(entry_id)
        key = (entry_id, knowledge.parameter.version)
        reused = key in self._entries
        if reused:
            entry = self._entries[key]
            if not entry.usable:
                raise PoolError("stale pool entry requires recheck")
            self.stats_data["hits"] += 1
        else:
            self.stats_data["misses"] += 1
            self._evict_for(knowledge.parameter_count, now=now)
            entry = PoolEntry(knowledge)
            self._entries[key] = entry
            self.stats_data["loads"] += 1
            self.stats_data["loaded_parameters"] += knowledge.parameter_count
            if key in self._retired:
                self.stats_data["reacquire_after_eviction"] += 1
                self._retired.remove(key)
        reference = (meeting_id, experience_id)
        if reference not in entry.references:
            entry.references.add(reference)
            entry.use_ticks.append(now)
        entry.reference_counts[reference] = entry.reference_counts.get(reference, 0) + 1
        entry.tiers[meeting_id] = tier
        entry.recovery_cost = max(0.0, float(recovery_cost))
        entry.queue_cost = max(0.0, float(queue_cost))
        entry.quality_risk = max(0.0, float(quality_risk))
        entry.quality_critical = entry.quality_critical or quality_critical
        return PoolLease(entry_id, key[1], meeting_id, experience_id, entry.knowledge, reused)

    def claim(self, lease: PoolLease, *, guaranteed_parameters: int = 0) -> tuple[str, str]:
        if guaranteed_parameters < 0:
            raise PoolError("guaranteed claim budget cannot be negative")
        if lease.key not in self._entries:
            raise PoolError("cannot claim evicted knowledge")
        entry = self._entries[lease.key]
        reference = (lease.meeting_id, lease.experience_id)
        if entry.reference_counts.get(reference, 0) <= 0:
            raise PoolError("a claim requires a live reference")
        entry.claims[reference] = entry.claims.get(reference, 0) + 1
        entry.guarantees[lease.experience_id] = max(
            guaranteed_parameters, entry.guarantees.get(lease.experience_id, 0),
        )
        self.stats_data["claims"] = self.stats_data.get("claims", 0) + 1
        return entry.primary_claim or reference

    def release_claim(self, lease: PoolLease) -> None:
        if lease.key not in self._entries:
            return
        entry = self._entries[lease.key]
        reference = (lease.meeting_id, lease.experience_id)
        count = entry.claims.get(reference, 0)
        if count <= 1:
            entry.claims.pop(reference, None)
        else:
            entry.claims[reference] = count - 1
        if not any(key[1] == lease.experience_id for key in entry.claims):
            entry.guarantees.pop(lease.experience_id, None)
        self.stats_data["claim_releases"] = self.stats_data.get("claim_releases", 0) + 1

    def release(self, lease: PoolLease, *, segment_closed: bool, has_downstream: bool) -> None:
        key = lease.key
        if key not in self._entries:
            return
        entry = self._entries[key]
        reference = (lease.meeting_id, lease.experience_id)
        count = entry.reference_counts.get(reference, 0)
        if count > 1:
            entry.reference_counts[reference] = count - 1
            return
        entry.reference_counts.pop(reference, None)
        entry.references.discard(reference)
        tier = entry.tiers.get(lease.meeting_id)
        if tier == "immediate" and segment_closed and not has_downstream:
            entry.tiers.pop(lease.meeting_id, None)
        elif tier == "meeting":
            entry.tiers[lease.meeting_id] = "meeting"
        elif not segment_closed:
            entry.tiers[lease.meeting_id] = "agenda"

    def end_meeting(self, meeting_id: str) -> None:
        for entry in self._entries.values():
            entry.references = {reference for reference in entry.references if reference[0] != meeting_id}
            entry.reference_counts = {
                reference: count for reference, count in entry.reference_counts.items()
                if reference[0] != meeting_id
            }
            entry.claims = {
                reference: count for reference, count in entry.claims.items()
                if reference[0] != meeting_id
            }
            entry.tiers.pop(meeting_id, None)
        for entry in self._entries.values():
            active_experiences = {reference[1] for reference in entry.claims}
            entry.guarantees = {
                experience_id: value for experience_id, value in entry.guarantees.items()
                if experience_id in active_experiences
            }

    def prefetch(
        self,
        entry_ids: Sequence[str],
        *,
        meeting_id: str,
        now: int,
        overlap_parameter_budget: int,
    ) -> tuple[PoolLease, ...]:
        """Prefetch is bounded by candidates, overlap budget and actual free capacity."""

        leases = []
        remaining = max(0, overlap_parameter_budget)
        for entry_id in dict.fromkeys(entry_ids):
            knowledge = self.library.get(entry_id)
            if knowledge.parameter_count > remaining:
                continue
            try:
                lease = self.acquire(
                    entry_id, meeting_id=meeting_id, experience_id="prefetch", now=now, tier="agenda"
                )
            except PoolError:
                continue
            leases.append(lease)
            remaining -= knowledge.parameter_count
            self.stats_data["prefetches"] += 1
        return tuple(leases)

    def recheck_versions(self) -> dict[str, list[str]]:
        impacted: dict[str, list[str]] = {}
        for key, entry in self._entries.items():
            if self.library.current_version(key[0]) != key[1]:
                entry.usable = False
                meetings = sorted({reference[0] for reference in entry.references})
                impacted[f"{key[0]}@{key[1]}"] = meetings
                self.stats_data["version_invalidations"] += 1
        return impacted

    def snapshot(self) -> dict[str, Any]:
        return {
            "capacity_parameters": self.capacity_parameters,
            "resident_parameters": self.resident_parameters,
            "claimed_parameters": sum(entry.claimed_parameters for entry in self._entries.values()),
            "unclaimed_parameters": sum(
                entry.knowledge.parameter_count for entry in self._entries.values() if not entry.claims
            ),
            "resident": [
                {
                    "reference": entry.knowledge.reference,
                    "references": sorted(entry.references),
                    "reference_counts": {f"{key[0]}::{key[1]}": value for key, value in entry.reference_counts.items()},
                    "claims": {f"{key[0]}::{key[1]}": value for key, value in entry.claims.items()},
                    "primary_claim": entry.primary_claim,
                    "guarantees": dict(entry.guarantees),
                    "tiers": dict(entry.tiers),
                    "usable": entry.usable,
                }
                for entry in self._entries.values()
            ],
            **self.stats_data,
        }
