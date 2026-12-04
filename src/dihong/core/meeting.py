"""Dependency-driven short meetings with quality gates and single-writer commits."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dihong.core.contracts import (
    ContractError,
    KnowledgeCatalog,
    Package,
    PackageResult,
)
from dihong.core.operators import PackageExecutor
from dihong.core.parameters import (
    ParameterGraph,
    ResidentLease,
    SharedParameterPool,
    TensorRef,
)
from dihong.core.quality import GateReport, evaluate_quality, quality_passed


class QualityGateError(RuntimeError):
    def __init__(self, node_id: str, reports: Sequence[GateReport]) -> None:
        self.node_id = node_id
        self.reports = tuple(reports)
        super().__init__(f"quality gate rejected node {node_id}")


class WriteVersionError(RuntimeError):
    pass


class VersionedStore:
    """Single-writer CAS; optional JSON persistence uses atomic replace and readback."""

    def __init__(self, writer_id: str, path: str | Path | None = None) -> None:
        self.writer_id = writer_id
        self.path = Path(path) if path is not None else None
        self._values: dict[str, Any] = {}
        self._versions: dict[str, int] = {}
        self._lock = threading.RLock()
        if self.path is not None and self.path.exists():
            document = json.loads(self.path.read_text(encoding="utf-8"))
            if document.get("schema") != "dihong.versioned-store.v1" or document.get("writer_id") != writer_id:
                raise WriteVersionError("persistent store schema or single-writer identity mismatch")
            self._values = dict(document.get("values", {}))
            self._versions = {key: int(value) for key, value in document.get("versions", {}).items()}
            if set(self._values) != set(self._versions):
                raise WriteVersionError("persistent store values and versions are inconsistent")

    def _document(self, values: dict[str, Any], versions: dict[str, int]) -> dict[str, Any]:
        return {
            "schema": "dihong.versioned-store.v1",
            "writer_id": self.writer_id,
            "values": values,
            "versions": versions,
        }

    def commit(self, writer_id: str, key: str, value: Any, base_version: int) -> int:
        with self._lock:
            if writer_id != self.writer_id:
                raise WriteVersionError("only the designated final writer may commit")
            current = self._versions.get(key, 0)
            if current != base_version:
                raise WriteVersionError(f"base version mismatch: current={current}, supplied={base_version}")
            next_values = dict(self._values)
            next_versions = dict(self._versions)
            next_values[key] = value
            next_versions[key] = current + 1
            document = self._document(next_values, next_versions)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_name(self.path.name + ".tmp")
                try:
                    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                        json.dump(document, handle, ensure_ascii=False, indent=2)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, self.path)
                    readback = json.loads(self.path.read_text(encoding="utf-8"))
                    if readback != document:
                        raise WriteVersionError("persistent store readback mismatch")
                finally:
                    if temporary.exists():
                        temporary.unlink()
            self._values = next_values
            self._versions = next_versions
            return current + 1

    def read(self, key: str) -> Any:
        with self._lock:
            return self._values[key]

    def version(self, key: str) -> int:
        with self._lock:
            return self._versions.get(key, 0)


@dataclass
class AgendaNode:
    node_id: str
    package: Package
    inputs: Mapping[str, Any]
    expected: Mapping[str, Any] | None = None
    depends_on: tuple[str, ...] | None = None
    router_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.depends_on is None:
            self.depends_on = self.package.contract.depends_on
        else:
            self.depends_on = tuple(self.depends_on)


@dataclass
class MeetingResult:
    meeting_id: str
    final_node: str
    outputs: dict[str, PackageResult]
    dependencies: dict[str, tuple[str, ...]]
    quality: dict[str, tuple[GateReport, ...]]
    order: list[str]
    events: list[dict[str, Any]]
    agenda_card_version: str = ""

    @property
    def final_value(self) -> Any:
        return self.outputs[self.final_node].value

    def assert_active(self, node_id: str) -> PackageResult:
        result = self.outputs[node_id]
        if result.status != "active":
            raise ContractError(f"node {node_id} is {result.status}: {result.invalidation_reason}")
        return result

    def invalidate(self, node_id: str, reason: str) -> list[str]:
        invalidated: list[str] = []

        def visit(current: str) -> None:
            result = self.outputs[current]
            if result.status == "needs_recheck":
                return
            result.status = "needs_recheck"
            result.invalidation_reason = reason
            invalidated.append(current)
            for candidate, dependencies in self.dependencies.items():
                if current in dependencies and candidate in self.outputs:
                    visit(candidate)

        visit(node_id)
        return invalidated

    def recheck_knowledge(self, knowledge_id: str, current_version: str) -> list[str]:
        invalidated: list[str] = []
        for node_id in self.order:
            output = self.outputs[node_id]
            for use in output.knowledge_usage:
                if use.ref.knowledge_id == knowledge_id and use.ref.version != current_version:
                    for changed in self.invalidate(
                        node_id,
                        f"knowledge {knowledge_id} changed from {use.ref.version} to {current_version}",
                    ):
                        if changed not in invalidated:
                            invalidated.append(changed)
                    break
        return invalidated

    def to_dict(self) -> dict[str, Any]:
        return {
            "meeting_id": self.meeting_id,
            "short": 1,
            "agenda_card_version": self.agenda_card_version,
            "final_node": self.final_node,
            "final_value": self.final_value,
            "order": self.order,
            "dependencies": {key: list(value) for key, value in self.dependencies.items()},
            "outputs": {key: value.to_dict() for key, value in self.outputs.items()},
            "quality": {
                key: [report.to_dict() for report in reports]
                for key, reports in self.quality.items()
            },
            "events": self.events,
        }


class ShortMeeting:
    def __init__(
        self,
        catalog: KnowledgeCatalog,
        executor: PackageExecutor | None = None,
        store: VersionedStore | None = None,
        agenda_card_version: str = "",
    ) -> None:
        self.catalog = catalog
        self.executor = executor or PackageExecutor()
        self.store = store
        self.agenda_card_version = agenda_card_version

    @staticmethod
    def _resolve_inputs(
        value: Any,
        outputs: Mapping[str, PackageResult],
        runtime_inputs: Mapping[str, Any],
    ) -> Any:
        if isinstance(value, Mapping) and "$from" in value and "$input" in value:
            raise ContractError("an input reference cannot use both $from and $input")
        if isinstance(value, Mapping) and "$input" in value:
            resolved: Any = runtime_inputs
            path = str(value["$input"])
            if path:
                for part in path.split("."):
                    if isinstance(resolved, Mapping) and part in resolved:
                        resolved = resolved[part]
                    elif isinstance(resolved, Sequence) and not isinstance(resolved, (str, bytes)):
                        resolved = resolved[int(part)]
                    else:
                        raise ContractError(f"missing runtime input path segment: {part}")
            return resolved
        if isinstance(value, Mapping) and "$from" in value:
            source = str(value["$from"])
            if source not in outputs:
                raise ContractError(f"input source has not executed: {source}")
            current: Any = outputs[source]
            if current.status != "active":
                raise ContractError(f"input source is not active: {source}")
            target = value.get("target", "result")
            if target == "result":
                resolved: Any = current
            elif target == "value":
                resolved = current.value
            elif target == "state":
                resolved = current.state
            else:
                raise ContractError(f"unknown input target: {target}")
            path = str(value.get("path", ""))
            if path:
                for part in path.split("."):
                    if isinstance(resolved, PackageResult) and part in {"value", "state", "evidence", "status"}:
                        resolved = getattr(resolved, part)
                    elif isinstance(resolved, Mapping):
                        if part not in resolved:
                            raise ContractError(f"missing input path segment: {part}")
                        resolved = resolved[part]
                    elif isinstance(resolved, Sequence) and not isinstance(resolved, (str, bytes)):
                        resolved = resolved[int(part)]
                    else:
                        raise ContractError(f"cannot traverse input path segment: {part}")
            return resolved
        if isinstance(value, Mapping):
            return {
                key: ShortMeeting._resolve_inputs(item, outputs, runtime_inputs)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return type(value)(ShortMeeting._resolve_inputs(item, outputs, runtime_inputs) for item in value)
        return value

    def run(
        self,
        meeting_id: str,
        nodes: Sequence[AgendaNode],
        final_node: str | None = None,
        *,
        task_inputs: Mapping[str, Any] | None = None,
        expectations: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> MeetingResult:
        runtime_inputs = task_inputs or {}
        if not nodes:
            raise ContractError("a short meeting needs agenda nodes")
        by_id = {node.node_id: node for node in nodes}
        if len(by_id) != len(nodes):
            raise ContractError("agenda node ids must be unique")
        for node in nodes:
            if node.depends_on != node.package.contract.depends_on:
                raise ContractError(f"agenda and package dependencies differ for {node.node_id}")
            if any(dependency not in by_id for dependency in node.depends_on):
                raise ContractError(f"missing agenda dependency for {node.node_id}")
        if final_node is None:
            depended = {dependency for node in nodes for dependency in node.depends_on}
            sinks = [node.node_id for node in nodes if node.node_id not in depended]
            if len(sinks) != 1:
                raise ContractError("short meeting requires an explicit final node when sinks are ambiguous")
            final_node = sinks[0]
        if final_node not in by_id:
            raise ContractError(f"unknown final node: {final_node}")

        events: list[dict[str, Any]] = []

        def emit(event_type: str, **payload: Any) -> None:
            events.append(
                {
                    "sequence": len(events) + 1,
                    "event_type": event_type,
                    "payload": payload,
                }
            )

        emit(
            "meeting_started",
            meeting_id=meeting_id,
            short=1,
            agenda_card_version=self.agenda_card_version,
            agenda_nodes=[node.node_id for node in nodes],
        )
        pending = list(nodes)
        outputs: dict[str, PackageResult] = {}
        quality: dict[str, tuple[GateReport, ...]] = {}
        order: list[str] = []
        while pending:
            ready = next(
                (node for node in pending if all(dep in outputs for dep in node.depends_on)),
                None,
            )
            if ready is None:
                raise ContractError("agenda contains a dependency cycle")
            for dependency in ready.depends_on:
                outputs[dependency]  # existence is guaranteed by readiness
                if outputs[dependency].status != "active":
                    raise ContractError(f"dependency is not active: {dependency}")
            pending.remove(ready)
            inputs = self._resolve_inputs(ready.inputs, outputs, runtime_inputs)
            activations = tuple(
                self.catalog.activate(ref, inputs, step=len(order) + 1)
                for ref in ready.package.contract.knowledge_refs
            )
            result = self.executor.execute(
                ready.package, inputs, activations, router_weight=ready.router_weight
            )
            inherited = tuple(
                evidence
                for dependency in ready.depends_on
                for evidence in outputs[dependency].evidence
            )
            result.evidence = tuple(dict.fromkeys((*inherited, *result.evidence)))
            expected = expectations.get(ready.node_id, ready.expected) if expectations is not None else ready.expected
            reports = evaluate_quality(ready.package.contract, result, expected)
            quality[ready.node_id] = reports
            emit(
                "quality_gate",
                node_id=ready.node_id,
                reports=[report.to_dict() for report in reports],
            )
            if not quality_passed(reports):
                emit("meeting_failed", node_id=ready.node_id, reason="quality_gate")
                raise QualityGateError(ready.node_id, reports)
            contract = ready.package.contract
            if contract.writes in {"W", "RW"}:
                if self.store is None:
                    raise ContractError("write package requires a VersionedStore")
                self.store.commit(
                    contract.agenda_owner,
                    contract.write_scope,
                    result.value,
                    contract.base_version,
                )
                emit(
                    "versioned_write",
                    node_id=ready.node_id,
                    write_scope=contract.write_scope,
                    base_version=contract.base_version,
                )
            result.metrics["depends_on"] = list(ready.depends_on)
            outputs[ready.node_id] = result
            order.append(ready.node_id)
            emit(
                "package_completed",
                node_id=ready.node_id,
                output_kind=result.output_kind,
                evidence=list(result.evidence),
                knowledge_usage=[
                    {"id": use.ref.knowledge_id, "version": use.ref.version, "step": use.step}
                    for use in result.knowledge_usage
                ],
            )
        emit("meeting_completed", final_node=final_node)
        return MeetingResult(
            meeting_id=meeting_id,
            final_node=final_node,
            outputs=outputs,
            dependencies={node.node_id: node.depends_on for node in nodes},
            quality=quality,
            order=order,
            events=events,
            agenda_card_version=self.agenda_card_version,
        )


@dataclass
class DynamicSeat:
    """One active experience reference; knowledge remains in the meeting's shared view."""

    lease: ResidentLease
    operator: str
    parameters: Any

    @property
    def ref(self) -> TensorRef:
        return self.lease.ref


class DynamicMeeting:
    """Direct-input meeting loop with module-local selection and in-meeting recall.

    This path consumes neither an ExecutionManual nor an external planner.
    General operators are shared functions, not per-expert objects.
    """

    def __init__(
        self,
        meeting_id: str,
        raw_input: Any,
        *,
        experience_graph: ParameterGraph,
        knowledge_graph: ParameterGraph,
        pool: SharedParameterPool,
        operators: Mapping[str, Callable[..., Mapping[str, Any]]],
    ) -> None:
        if not meeting_id:
            raise ContractError("a dynamic meeting needs an identity")
        if experience_graph.kind != "experience" or knowledge_graph.kind != "knowledge":
            raise ContractError("dynamic meeting graph kinds differ")
        self.meeting_id = meeting_id
        self.experience_graph = experience_graph
        self.knowledge_graph = knowledge_graph
        self.pool = pool
        self.operators = dict(operators)
        self.state: dict[str, Any] = {"input": raw_input, "inputs": [raw_input]}
        self.seats: dict[str, DynamicSeat] = {}
        self.knowledge_view: dict[str, Any] = {}
        self.knowledge_usage: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.finished = False
        self._knowledge_leases: dict[str, ResidentLease] = {}
        self._outputs: list[Any] = []
        self._stream: list[Any] = []
        self._emit("meeting_started", raw_input=raw_input)

    def _emit(self, event_type: str, **payload: Any) -> None:
        self.events.append({
            "sequence": len(self.events) + 1,
            "event_type": event_type,
            "payload": payload,
        })

    def _ensure_active(self) -> None:
        if self.finished:
            raise ContractError("meeting is already finished")

    def run_step(
        self,
        module: str,
        count: int,
        *,
        score: Callable[[TensorRef], float],
    ) -> tuple[Any, ...]:
        """Select exactly count candidates from one module, then execute them in order."""

        self._ensure_active()
        refs = self.experience_graph.select(module, count, score)
        selected: list[DynamicSeat] = []
        added: list[DynamicSeat] = []
        try:
            for ref in refs:
                existing = self.seats.get(ref.parameter_id)
                if existing is not None:
                    if existing.ref.key != ref.key:
                        raise ContractError(
                            f"experience {ref.parameter_id} has a hot version; release its old seat before refreshing"
                        )
                    selected.append(existing)
                    continue
                lease = self.pool.acquire(
                    self.experience_graph,
                    ref.parameter_id,
                    version=ref.version,
                    meeting_id=self.meeting_id,
                    seat_id=ref.parameter_id,
                )
                payload = lease.value
                if not isinstance(payload, Mapping) or not all(
                    key in payload for key in ("operator", "parameters")
                ):
                    raise ContractError("an experience payload requires operator and parameters")
                operator_name = str(payload["operator"])
                if operator_name not in self.operators or not callable(self.operators[operator_name]):
                    raise ContractError(f"unknown dynamic operator: {operator_name}")
                seat = DynamicSeat(lease, operator_name, payload["parameters"])
                self.seats[ref.parameter_id] = seat
                added.append(seat)
                selected.append(seat)
        except Exception:
            for seat in reversed(added):
                self.seats.pop(seat.ref.parameter_id, None)
                if seat.lease.active:
                    self.pool.release(seat.lease)
            raise

        self._emit(
            "experiences_selected",
            module=module,
            count=count,
            references=[seat.ref.key for seat in selected],
        )
        working_state = dict(self.state)
        outputs: list[Any] = []
        streamed: list[Any] = []
        for seat in selected:
            def recall(knowledge_id: str, version: str | None = None, _seat=seat):
                return self.recall_knowledge(_seat.ref.parameter_id, knowledge_id, version)

            result = self.operators[seat.operator](working_state, seat.parameters, recall)
            if not isinstance(result, Mapping) or "output" not in result:
                raise ContractError("a dynamic operator result requires an output")
            state_update = result.get("state", {})
            if not isinstance(state_update, Mapping):
                raise ContractError("dynamic operator state updates must be mappings")
            working_state.update(state_update)
            outputs.append(result["output"])
            streamed.extend(tuple(result.get("stream", ())))
        self.state = working_state
        self._outputs.extend(outputs)
        self._stream.extend(streamed)
        self._emit("meeting_step_completed", module=module, outputs=outputs)
        return tuple(outputs)

    def recall_knowledge(
        self, experience_id: str, knowledge_id: str, version: str | None = None
    ) -> Any:
        """Any active seat may recall; domain and needs_recheck are not recall gates."""

        self._ensure_active()
        if experience_id not in self.seats:
            raise ContractError("only an active experience seat can recall knowledge")
        ref = self.knowledge_graph.get(knowledge_id, version)
        if ref.key in self.knowledge_view:
            return self.knowledge_view[ref.key]
        lease = self.pool.acquire(
            self.knowledge_graph,
            knowledge_id,
            version=ref.version,
            meeting_id=self.meeting_id,
            seat_id=experience_id,
        )
        self._knowledge_leases[ref.key] = lease
        self.knowledge_view[ref.key] = lease.value
        usage = {
            "reference": ref.key,
            "recalled_by": experience_id,
            "step": len(self.knowledge_usage) + 1,
        }
        self.knowledge_usage.append(usage)
        self._emit("knowledge_recalled", **usage)
        return lease.value

    def release_knowledge(self, knowledge_id: str, version: str | None = None) -> None:
        self._ensure_active()
        if version is not None:
            key = f"{knowledge_id}@{version}"
        else:
            matches = sorted(
                key for key in self._knowledge_leases
                if key.startswith(f"{knowledge_id}@")
            )
            if len(matches) != 1:
                raise ContractError(
                    "releasing knowledge without a version requires exactly one active version"
                )
            key = matches[0]
        lease = self._knowledge_leases.pop(key, None)
        if lease is None:
            raise ContractError(f"knowledge is not active in this meeting: {key}")
        self.pool.release(lease)
        del self.knowledge_view[key]
        self._emit("knowledge_released", reference=key)

    def pin_experience(self, experience_id: str, enabled: bool = True) -> None:
        self._ensure_active()
        try:
            seat = self.seats[experience_id]
        except KeyError as error:
            raise ContractError(f"unknown active experience: {experience_id}") from error
        self.pool.pin(seat.lease, enabled)
        self._emit("experience_pin_changed", reference=seat.ref.key, pinned=enabled)

    def release_experience(self, experience_id: str) -> None:
        self._ensure_active()
        try:
            seat = self.seats.pop(experience_id)
        except KeyError as error:
            raise ContractError(f"unknown active experience: {experience_id}") from error
        self.pool.release(seat.lease)
        self._emit("experience_released", reference=seat.ref.key)

    def add_input(self, value: Any) -> None:
        self._ensure_active()
        self.state["input"] = value
        self.state.setdefault("inputs", []).append(value)
        self._emit("incremental_input", value=value)

    def stream_output(self):
        self._ensure_active()
        while self._stream:
            yield self._stream.pop(0)

    def snapshot(self) -> dict[str, Any]:
        pool = self.pool.snapshot()
        return {
            "meeting_id": self.meeting_id,
            "state": dict(self.state),
            "seats": {key: seat.ref.key for key, seat in sorted(self.seats.items())},
            "knowledge": sorted(self.knowledge_view),
            "outputs": tuple(self._outputs),
            "pending_stream": tuple(self._stream),
            "used_bytes": pool["used_bytes"],
            "finished": self.finished,
            "event_count": len(self.events),
        }

    def finish(self) -> None:
        self._ensure_active()
        for experience_id in list(self.seats):
            self.release_experience(experience_id)
        for key, lease in list(self._knowledge_leases.items()):
            self.pool.release(lease)
            del self._knowledge_leases[key]
            del self.knowledge_view[key]
        self.finished = True
        self._emit("meeting_finished")
