"""Measured lightweight resource records and multi-meeting admission control."""

from __future__ import annotations

import math
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


class ResourceError(ValueError):
    pass


@dataclass(frozen=True)
class ResourceRecord:
    operation: str
    wall_ms: float
    cpu_ms: float
    python_current_bytes: int
    python_peak_bytes: int
    logical_operator_calls: int
    expert_parameters: int
    knowledge_referenced_parameters: int
    knowledge_unique_parameters: int
    gpu_bytes: int | None = None


class ResourceLedger:
    """Wall/CPU/Python allocation are measured; unavailable GPU values remain unknown."""

    def __init__(self) -> None:
        self.records: list[ResourceRecord] = []

    @contextmanager
    def measure(
        self,
        operation: str,
        *,
        logical_operator_calls: int = 0,
        expert_parameters: int = 0,
        knowledge_referenced_parameters: int = 0,
        knowledge_unique_parameters: int = 0,
    ) -> Iterator[None]:
        started_tracing = not tracemalloc.is_tracing()
        if started_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        current_before, _ = tracemalloc.get_traced_memory()
        wall = time.perf_counter()
        cpu = time.process_time()
        try:
            yield
        finally:
            cpu_ms = (time.process_time() - cpu) * 1000.0
            wall_ms = (time.perf_counter() - wall) * 1000.0
            current, peak = tracemalloc.get_traced_memory()
            self.records.append(ResourceRecord(
                operation, wall_ms, cpu_ms, max(0, current - current_before), peak,
                logical_operator_calls, expert_parameters,
                knowledge_referenced_parameters, knowledge_unique_parameters, None,
            ))
            if started_tracing:
                tracemalloc.stop()

    @staticmethod
    def _percentile(values: list[float], fraction: float) -> float:
        if not values:
            raise ResourceError("no resource records")
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        low = math.floor(position)
        high = math.ceil(position)
        if low == high:
            return ordered[low]
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)

    def summary(self) -> dict[str, Any]:
        walls = [record.wall_ms for record in self.records]
        return {
            "samples": len(self.records),
            "wall_ms": {
                "p50": self._percentile(walls, 0.50),
                "p95": self._percentile(walls, 0.95),
                "p99": self._percentile(walls, 0.99),
                "max": max(walls),
            },
            "cpu_ms_total": math.fsum(record.cpu_ms for record in self.records),
            "python_peak_bytes": max(record.python_peak_bytes for record in self.records),
            "logical_operator_calls": sum(record.logical_operator_calls for record in self.records),
            "expert_parameters": sum(record.expert_parameters for record in self.records),
            "knowledge_referenced_parameters": sum(record.knowledge_referenced_parameters for record in self.records),
            "knowledge_unique_parameters": sum(record.knowledge_unique_parameters for record in self.records),
            "gpu_bytes": None,
            "scope": "lightweight native mechanisms only; no trained full-size workload",
        }


@dataclass
class MeetingAllocation:
    meeting_id: str
    risk: float
    resident_parameters: int
    arrival: int
    state: str = "queued"
    compute_slots: int = 0


class MultiMeetingScheduler:
    """Queue or swap at explicit boundaries; never interrupt an executing expert."""

    def __init__(self, *, max_compute_slots: int, max_resident_parameters: int) -> None:
        if max_compute_slots <= 0 or max_resident_parameters <= 0:
            raise ResourceError("resource limits must be positive")
        self.max_compute_slots = max_compute_slots
        self.max_resident_parameters = max_resident_parameters
        self._meetings: dict[str, MeetingAllocation] = {}
        self._arrival = 0
        self.peak_compute_slots = 0
        self.peak_resident_parameters = 0

    @property
    def active_slots(self) -> int:
        return sum(item.compute_slots for item in self._meetings.values())

    @property
    def resident_parameters(self) -> int:
        return sum(
            item.resident_parameters for item in self._meetings.values()
            if item.state in {"active", "waiting_external", "swapped"}
        )

    def register(self, meeting_id: str, *, risk: float, resident_parameters: int) -> MeetingAllocation:
        if meeting_id in self._meetings or resident_parameters < 0:
            raise ResourceError("invalid meeting allocation")
        self._arrival += 1
        item = MeetingAllocation(meeting_id, float(risk), resident_parameters, self._arrival)
        self._meetings[meeting_id] = item
        self._drain()
        return item

    def _drain(self) -> None:
        candidates = sorted(
            (item for item in self._meetings.values() if item.state == "queued"),
            key=lambda item: (-item.risk, item.arrival),
        )
        for item in candidates:
            if self.active_slots >= self.max_compute_slots:
                break
            if self.resident_parameters + item.resident_parameters > self.max_resident_parameters:
                continue
            item.state = "active"
            item.compute_slots = 1
            self.peak_compute_slots = max(self.peak_compute_slots, self.active_slots)
            self.peak_resident_parameters = max(self.peak_resident_parameters, self.resident_parameters)

    def waiting_external(self, meeting_id: str) -> None:
        item = self._meetings[meeting_id]
        if item.state != "active":
            raise ResourceError("only active meetings can wait")
        item.state = "waiting_external"
        item.compute_slots = 0
        self._drain()

    def resume(self, meeting_id: str) -> MeetingAllocation:
        item = self._meetings[meeting_id]
        if item.state != "waiting_external":
            raise ResourceError("meeting is not waiting")
        item.state = "queued"
        self._drain()
        return item

    def complete(self, meeting_id: str) -> None:
        item = self._meetings[meeting_id]
        item.state = "completed"
        item.compute_slots = 0
        item.resident_parameters = 0
        self._drain()

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_slots": self.active_slots,
            "resident_parameters": self.resident_parameters,
            "peak_compute_slots": self.peak_compute_slots,
            "peak_resident_parameters": self.peak_resident_parameters,
            "meetings": {
                key: {"state": item.state, "compute_slots": item.compute_slots, "risk": item.risk}
                for key, item in self._meetings.items()
            },
        }
