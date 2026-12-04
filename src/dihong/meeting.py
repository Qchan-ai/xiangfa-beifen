from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import AgendaNode, ExpertContext, ExpertResult
from .quality import QualityGateError, reports_passed, run_gates


class AgendaError(RuntimeError):
    pass


class CapabilityNotFound(RuntimeError):
    pass


class EventLog:
    def __init__(self, path: Path | None = None, meeting_id: str | None = None) -> None:
        self.path = path
        self.meeting_id = meeting_id or uuid.uuid4().hex
        self.events: list[dict[str, Any]] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        event = {
            "sequence": len(self.events) + 1,
            "meeting_id": self.meeting_id,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "payload": payload,
        }
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event


class ExpertRegistry:
    def __init__(self) -> None:
        self._by_id: dict[str, Any] = {}
        self._by_capability: dict[str, list[Any]] = {}
        self.gate_calls: dict[str, int] = {}

    def register(self, expert: Any) -> None:
        contract = expert.contract
        if contract.expert_id in self._by_id:
            raise AgendaError(f"Duplicate expert id: {contract.expert_id}")
        self._by_id[contract.expert_id] = expert
        self._by_capability.setdefault(contract.capability, []).append(expert)

    def select(self, capability: str, event_log: EventLog, node_id: str) -> Any:
        self.gate_calls[capability] = self.gate_calls.get(capability, 0) + 1
        candidates = self._by_capability.get(capability, [])
        event_log.emit("capability_gate", node_id=node_id, capability=capability, checked_candidates=len(candidates))
        if not candidates:
            raise CapabilityNotFound(f"No expert registered for capability: {capability}")
        selected = candidates[-1]
        event_log.emit(
            "expert_selected",
            node_id=node_id,
            expert_id=selected.contract.expert_id,
            expert_version=selected.contract.version,
        )
        return selected


@dataclass
class MeetingResult:
    meeting_id: str
    task: str
    final_node: str
    outputs: dict[str, ExpertResult]
    order: list[str]
    dependencies: dict[str, tuple[str, ...]]
    gate_reports: dict[str, list[dict[str, Any]]]
    pool_stats: dict[str, Any]
    duration_ms: float
    event_log: EventLog

    @property
    def final_value(self) -> Any:
        return self.outputs[self.final_node].value

    def assert_active(self, node_id: str) -> ExpertResult:
        result = self.outputs[node_id]
        if result.status != "active":
            raise AgendaError(f"Node {node_id} is {result.status}: {result.invalidation_reason}")
        return result

    def invalidate(self, node_id: str, reason: str) -> list[str]:
        if node_id not in self.outputs:
            raise AgendaError(f"Unknown node: {node_id}")
        invalidated: list[str] = []
        stack = [node_id]
        while stack:
            current = stack.pop()
            result = self.outputs[current]
            if result.status == "superseded":
                continue
            result.status = "superseded"
            result.invalidation_reason = reason
            invalidated.append(current)
            self.event_log.emit("cascade_invalidate", node_id=current, caused_by=node_id, reason=reason)
            stack.extend(
                candidate for candidate, dependencies in self.dependencies.items()
                if current in dependencies and candidate in self.outputs
            )
        return invalidated

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id,
            "task": self.task,
            "final_node": self.final_node,
            "order": self.order,
            "dependencies": {key: list(value) for key, value in self.dependencies.items()},
            "outputs": {
                key: {
                    "expert_id": value.expert_id,
                    "expert_version": value.expert_version,
                    "output_kind": value.output_kind,
                    "value": value.value,
                    "evidence": value.evidence,
                    "knowledge_usage": value.knowledge_usage,
                    "depends_on": list(value.depends_on),
                    "metrics": value.metrics,
                    "status": value.status,
                    "invalidation_reason": value.invalidation_reason,
                }
                for key, value in self.outputs.items()
            },
            "gate_reports": self.gate_reports,
            "pool_stats": self.pool_stats,
            "duration_ms": self.duration_ms,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


class MeetingRunner:
    def __init__(self, registry: ExpertRegistry, event_log: EventLog, pool: Any | None = None) -> None:
        self.registry = registry
        self.event_log = event_log
        self.pool = pool

    def run(
        self,
        task: str,
        nodes: list[AgendaNode],
        final_node: str | None = None,
        ablate: bool = False,
    ) -> MeetingResult:
        if not nodes:
            raise AgendaError("A meeting requires at least one agenda node")
        by_id = {node.node_id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise AgendaError("Agenda node ids must be unique")
        for node in nodes:
            missing = [dependency for dependency in node.depends_on if dependency not in by_id]
            if missing:
                raise AgendaError(f"Node {node.node_id} has missing dependencies: {missing}")
        chosen_final = final_node or nodes[-1].node_id
        if chosen_final not in by_id:
            raise AgendaError(f"Unknown final node: {chosen_final}")

        started = time.perf_counter()
        self.event_log.emit("meeting_started", task=task, agenda_nodes=[node.node_id for node in nodes])
        outputs: dict[str, ExpertResult] = {}
        order: list[str] = []
        gate_reports: dict[str, list[dict[str, Any]]] = {}
        pending = list(nodes)

        while pending:
            ready = next(
                (node for node in pending if all(dependency in outputs for dependency in node.depends_on)),
                None,
            )
            if ready is None:
                raise AgendaError("Agenda contains a dependency cycle")
            for dependency in ready.depends_on:
                if outputs[dependency].status != "active":
                    raise AgendaError(f"Dependency {dependency} is not active")
            pending.remove(ready)
            inputs = self._resolve_inputs(ready.inputs, outputs)
            expert = self.registry.select(ready.capability, self.event_log, ready.node_id)
            contract = expert.contract
            depth = ready.depth or contract.depth
            context = ExpertContext(self.event_log.meeting_id, ready.node_id, depth, ablate=ablate)
            self.event_log.emit("expert_started", node_id=ready.node_id, expert_id=contract.expert_id, depth=depth)
            result = expert.run(inputs, context)
            if not isinstance(result, ExpertResult):
                raise AgendaError(f"Expert {contract.expert_id} returned an invalid result object")
            if result.expert_id != contract.expert_id or result.expert_version != contract.version:
                raise AgendaError("Expert result identity does not match the selected contract")
            if result.output_kind != contract.output_kind:
                raise AgendaError("Expert result output_kind violates its contract")
            result.depends_on = ready.depends_on

            gate_names = tuple(dict.fromkeys(ready.gates + (("knowledge_participation",) if contract.recall.refs else ())))
            reports = run_gates(gate_names, result, contract)
            gate_reports[ready.node_id] = reports
            self.event_log.emit("quality_gate", node_id=ready.node_id, reports=reports)
            if not reports_passed(reports):
                self.event_log.emit("meeting_failed", node_id=ready.node_id, reason="quality_gate")
                raise QualityGateError(ready.node_id, reports)

            outputs[ready.node_id] = result
            order.append(ready.node_id)
            self.event_log.emit(
                "expert_completed",
                node_id=ready.node_id,
                output_kind=result.output_kind,
                knowledge_usage=result.knowledge_usage,
                metrics=result.metrics,
            )

        duration_ms = (time.perf_counter() - started) * 1000.0
        pool_stats = self.pool.stats() if self.pool is not None else {}
        result = MeetingResult(
            meeting_id=self.event_log.meeting_id,
            task=task,
            final_node=chosen_final,
            outputs=outputs,
            order=order,
            dependencies={node.node_id: node.depends_on for node in nodes},
            gate_reports=gate_reports,
            pool_stats=pool_stats,
            duration_ms=duration_ms,
            event_log=self.event_log,
        )
        self.event_log.emit("meeting_completed", final_node=chosen_final, duration_ms=duration_ms)
        return result

    @staticmethod
    def _resolve_inputs(inputs: dict[str, Any], outputs: dict[str, ExpertResult]) -> dict[str, Any]:
        def resolve(value: Any) -> Any:
            if isinstance(value, dict) and "$from" in value:
                source_id = value["$from"]
                if source_id not in outputs:
                    raise AgendaError(f"Input source has not run: {source_id}")
                source = outputs[source_id]
                if source.status != "active":
                    raise AgendaError(f"Input source is not active: {source_id}")
                current = source.value
                path = value.get("path", "")
                if path:
                    for part in str(path).split("."):
                        if isinstance(current, dict):
                            if part not in current:
                                raise AgendaError(f"Input path is missing: {part}")
                            current = current[part]
                        elif isinstance(current, list):
                            current = current[int(part)]
                        else:
                            raise AgendaError(f"Cannot traverse input path at: {part}")
                return current
            if isinstance(value, dict):
                return {key: resolve(item) for key, item in value.items()}
            if isinstance(value, list):
                return [resolve(item) for item in value]
            return value

        return {key: resolve(value) for key, value in inputs.items()}
