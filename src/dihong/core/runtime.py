"""Resumable, dynamic, streaming and multi-scale native meeting mechanisms."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from dihong.core.contracts import (
    ContractError,
    KnowledgeActivation,
    KnowledgeCatalog,
    KnowledgeRef,
    PackageResult,
)
from dihong.core.general_operators import NativeOperatorExecutor
from dihong.core.manual import ExecutionManual
from dihong.core.meeting import AgendaNode, QualityGateError, ShortMeeting, VersionedStore
from dihong.core.quality import evaluate_quality, quality_passed


class RuntimeStateError(ValueError):
    pass


@dataclass
class TraceSegment:
    segment_id: str
    input_start: int
    input_end: int
    sealed: bool = False
    cross_references: int = 0
    invalidated: bool = False
    trace: dict[str, Any] | None = field(default_factory=dict)


@dataclass
class MeetingSession:
    meeting_id: str
    nodes: dict[str, AgendaNode]
    pending: list[str]
    final_node: str
    task_inputs: dict[str, Any]
    expectations: dict[str, Mapping[str, Any]]
    outputs: dict[str, PackageResult] = field(default_factory=dict)
    shared_state: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    state: str = "active"
    external_requests: dict[str, Any] = field(default_factory=dict)
    receipts: dict[str, Any] = field(default_factory=dict)
    segments: dict[str, TraceSegment] = field(default_factory=dict)
    input_chunks: tuple[Any, ...] = ()
    execution_counts: dict[str, int] = field(default_factory=dict)
    agenda_card_version: str = ""

    def event(self, event_type: str, **payload: Any) -> None:
        self.events.append({"sequence": len(self.events) + 1, "event_type": event_type, "payload": payload})
        for segment in self.segments.values():
            if not segment.sealed and not segment.invalidated:
                segment.trace.setdefault("events", []).append(self.events[-1])


class MeetingRuntime:
    def __init__(
        self,
        catalog: KnowledgeCatalog,
        *,
        executor: NativeOperatorExecutor | None = None,
        store: VersionedStore | None = None,
    ) -> None:
        self.catalog = catalog
        self.executor = executor or NativeOperatorExecutor()
        self.store = store
        self._tickets = 0

    def start(
        self,
        meeting_id: str,
        manual: ExecutionManual,
        *,
        task_inputs: Mapping[str, Any],
        expectations: Mapping[str, Mapping[str, Any]],
        input_chunks: Sequence[Any] = (),
    ) -> MeetingSession:
        nodes = {node.node_id: copy.deepcopy(node) for node in manual.nodes}
        if len(nodes) != len(manual.nodes) or manual.final_node not in nodes:
            raise RuntimeStateError("invalid dynamic manual")
        session = MeetingSession(
            meeting_id, nodes, list(nodes), manual.final_node, copy.deepcopy(dict(task_inputs)),
            copy.deepcopy(dict(expectations)), agenda_card_version=manual.reference,
            input_chunks=tuple(input_chunks),
        )
        session.segments["segment-0"] = TraceSegment("segment-0", 0, len(session.input_chunks))
        session.event("meeting_started", short=0, agenda_card_version=manual.reference)
        return session

    def _ready(self, session: MeetingSession) -> AgendaNode | None:
        for node_id in session.pending:
            node = session.nodes[node_id]
            if all(dependency in session.outputs for dependency in node.package.contract.depends_on):
                return node
        return None

    def run_ready(self, session: MeetingSession) -> MeetingSession:
        if session.state != "active":
            raise RuntimeStateError(f"meeting is not active: {session.state}")
        while session.pending:
            node = self._ready(session)
            if node is None:
                raise RuntimeStateError("agenda has a cycle or unavailable dependency")
            contract = node.package.contract
            for dependency in contract.depends_on:
                if session.outputs[dependency].status != "active":
                    raise RuntimeStateError("dependency needs recheck")
            inputs = ShortMeeting._resolve_inputs(node.inputs, session.outputs, session.task_inputs)
            if contract.context_ref:
                if contract.context_ref not in session.shared_state:
                    raise RuntimeStateError(f"missing shared context: {contract.context_ref}")
                inputs["context"] = copy.deepcopy(session.shared_state[contract.context_ref])
            activations = tuple(
                self.catalog.activate(ref, inputs, step=session.execution_counts.get(node.node_id, 0) + 1)
                for ref in contract.knowledge_refs
            )
            result = self.executor.execute(node.package, inputs, activations, node.router_weight)
            inherited = tuple(
                evidence for dependency in contract.depends_on for evidence in session.outputs[dependency].evidence
            )
            result.evidence = tuple(dict.fromkeys((*inherited, *result.evidence)))
            expected = session.expectations.get(node.node_id, node.expected)
            reports = evaluate_quality(contract, result, expected)
            session.event(
                "quality_gate", node_id=node.node_id,
                reports=[report.to_dict() for report in reports],
            )
            if not quality_passed(reports):
                session.state = "failed"
                raise QualityGateError(node.node_id, reports)
            if contract.writes in {"W", "RW"}:
                if self.store is None:
                    raise RuntimeStateError("write package requires a store")
                self.store.commit(
                    contract.agenda_owner, contract.write_scope, result.value, contract.base_version
                )
                session.event("versioned_write", node_id=node.node_id, base_version=contract.base_version)
            session.outputs[node.node_id] = result
            session.shared_state[contract.output_target] = result.state if result.state is not None else result.value
            session.pending.remove(node.node_id)
            session.execution_counts[node.node_id] = session.execution_counts.get(node.node_id, 0) + 1
            session.event(
                "package_completed", node_id=node.node_id, execution=session.execution_counts[node.node_id],
                evidence=list(result.evidence), output_kind=result.output_kind,
            )
        if not session.pending:
            session.state = "completed"
            session.event("meeting_completed", final_node=session.final_node)
        return session

    def append_node(self, session: MeetingSession, node: AgendaNode, *, final: bool = False) -> None:
        if session.state not in {"active", "completed"}:
            raise RuntimeStateError("cannot append agenda in current state")
        if node.node_id in session.nodes:
            raise RuntimeStateError("duplicate dynamic agenda node")
        missing = set(node.package.contract.depends_on) - set(session.nodes)
        if missing:
            raise RuntimeStateError(f"new agenda dependencies are missing: {sorted(missing)}")
        session.nodes[node.node_id] = copy.deepcopy(node)
        session.pending.append(node.node_id)
        if final:
            session.final_node = node.node_id
        session.state = "active"
        session.event("agenda_appended", node_id=node.node_id, final=final)

    def wait_external(self, session: MeetingSession, request: Mapping[str, Any]) -> str:
        if session.state not in {"active", "completed"}:
            raise RuntimeStateError("external wait requires a live meeting")
        self._tickets += 1
        ticket = f"{session.meeting_id}.external-{self._tickets}"
        session.external_requests[ticket] = copy.deepcopy(dict(request))
        session.state = "waiting_external"
        session.event("waiting_external", ticket=ticket, recover_ref=f"meeting://{session.meeting_id}/live")
        return ticket

    def resume(self, session: MeetingSession, ticket: str, receipt: Any) -> MeetingSession:
        if session.state != "waiting_external" or ticket not in session.external_requests:
            raise RuntimeStateError("unknown external resumption ticket")
        session.receipts[ticket] = copy.deepcopy(receipt)
        session.task_inputs.setdefault("external", {})[ticket] = copy.deepcopy(receipt)
        session.task_inputs["latest_receipt"] = copy.deepcopy(receipt)
        session.state = "active"
        session.event("external_resumed", ticket=ticket, replayed_nodes=0)
        return session

    def seal_segment(self, session: MeetingSession, segment_id: str) -> None:
        segment = session.segments[segment_id]
        segment.sealed = True
        session.event("segment_sealed", segment_id=segment_id)

    def add_cross_reference(self, session: MeetingSession, source_segment: str, target_segment: str) -> None:
        if target_segment not in session.segments:
            raise RuntimeStateError("unknown target segment")
        session.segments[source_segment].cross_references += 1
        session.event("trace_cross_reference", source=source_segment, target=target_segment)

    def clean_traces(self, session: MeetingSession) -> dict[str, str]:
        results = {}
        for segment_id, segment in session.segments.items():
            if segment.sealed and segment.cross_references == 0:
                segment.trace = None
                results[segment_id] = "released"
                session.event("trace_released", segment_id=segment_id)
            else:
                results[segment_id] = "retained"
                session.event(
                    "trace_retained", segment_id=segment_id,
                    sealed=segment.sealed, cross_references=segment.cross_references,
                )
        return results

    def incremental_input(self, session: MeetingSession, chunks: Sequence[Any]) -> dict[str, Any]:
        new = tuple(chunks)
        old = session.input_chunks
        lcp = 0
        for left, right in zip(old, new, strict=False):
            if left != right:
                break
            lcp += 1
        invalidated_segments = []
        for segment in session.segments.values():
            if segment.input_end > lcp:
                segment.invalidated = True
                segment.sealed = False
                invalidated_segments.append(segment.segment_id)
        invalidated_nodes = []
        for node_id, output in session.outputs.items():
            if invalidated_segments and output.status == "active":
                output.status = "needs_recheck"
                output.invalidation_reason = f"incremental input changed at {lcp}"
                invalidated_nodes.append(node_id)
                if node_id not in session.pending:
                    session.pending.append(node_id)
        session.input_chunks = new
        session.state = "active"
        session.event(
            "incremental_lcp", previous=len(old), current=len(new), lcp=lcp,
            invalidated_segments=invalidated_segments, invalidated_nodes=invalidated_nodes,
        )
        return {"lcp": lcp, "invalidated_segments": invalidated_segments, "invalidated_nodes": invalidated_nodes}

    def stream_output(self, session: MeetingSession, chunks: Sequence[Any]) -> Iterator[dict[str, Any]]:
        for index, chunk in enumerate(chunks):
            session.event("stream_output", stream_index=index, sealed=False)
            yield {"meeting_id": session.meeting_id, "index": index, "chunk": chunk, "segment_sealed": False}

    def invalidate(self, session: MeetingSession, node_id: str, reason: str) -> list[str]:
        changed = []

        def visit(current: str) -> None:
            output = session.outputs[current]
            if output.status == "needs_recheck":
                return
            output.status = "needs_recheck"
            output.invalidation_reason = reason
            changed.append(current)
            if current not in session.pending:
                session.pending.append(current)
            for candidate_id, candidate in session.nodes.items():
                if current in candidate.package.contract.depends_on and candidate_id in session.outputs:
                    visit(candidate_id)

        visit(node_id)
        session.state = "active"
        session.event("negative_cascade", source=node_id, invalidated=changed)
        return changed


    def export_checkpoint(self, session: MeetingSession, path: str | Path) -> Path:
        from dihong.core.persistence import _manual_from_dict

        manual = ExecutionManual(
            session.meeting_id + ".checkpoint", 1, 0, tuple(session.nodes.values()),
            session.final_node, "meeting-runtime", "resumable live-state checkpoint",
        )
        outputs = {}
        for node_id, result in session.outputs.items():
            outputs[node_id] = {
                "package_id": result.package_id, "package_version": result.package_version,
                "output_kind": result.output_kind, "value": result.value, "state": result.state,
                "evidence": list(result.evidence), "metrics": result.metrics,
                "status": result.status, "invalidation_reason": result.invalidation_reason,
                "knowledge_usage": [
                    {
                        "ref": {
                            "knowledge_id": use.ref.knowledge_id, "version": use.ref.version,
                            "applicable_to": use.ref.applicable_to, "status": use.ref.status,
                            "supersedes": use.ref.supersedes, "cap_exception": use.ref.cap_exception,
                        },
                        "parameters": list(use.parameters), "step": use.step,
                    }
                    for use in result.knowledge_usage
                ],
            }
        payload = {
            "manual": manual.to_dict(), "meeting_id": session.meeting_id,
            "pending": session.pending, "final_node": session.final_node,
            "task_inputs": session.task_inputs, "expectations": session.expectations,
            "outputs": outputs, "shared_state": session.shared_state, "events": session.events,
            "state": session.state, "external_requests": session.external_requests,
            "receipts": session.receipts,
            "segments": [dict(segment.__dict__) for segment in session.segments.values()],
            "input_chunks": session.input_chunks, "execution_counts": session.execution_counts,
            "agenda_card_version": session.agenda_card_version,
        }
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        document = {
            "schema": "dihong.meeting-checkpoint.v1", "payload": payload,
            "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        readback = json.loads(target.read_text(encoding="utf-8"))
        expected = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        if readback.get("sha256") != expected:
            raise RuntimeStateError("checkpoint readback hash mismatch")
        _manual_from_dict(readback["payload"]["manual"])
        return target

    def import_checkpoint(self, path: str | Path) -> MeetingSession:
        from dihong.core.persistence import _manual_from_dict

        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document.get("schema") != "dihong.meeting-checkpoint.v1":
            raise RuntimeStateError("unknown meeting checkpoint schema")
        payload = document["payload"]
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
        if hashlib.sha256(serialized.encode("utf-8")).hexdigest() != document.get("sha256"):
            raise RuntimeStateError("meeting checkpoint hash mismatch")
        manual = _manual_from_dict(payload["manual"])
        outputs = {}
        for node_id, item in payload["outputs"].items():
            uses = tuple(
                KnowledgeActivation(
                    KnowledgeRef(**use["ref"]), tuple(use["parameters"]), int(use["step"]),
                )
                for use in item["knowledge_usage"]
            )
            outputs[node_id] = PackageResult(
                item["package_id"], item["package_version"], item["output_kind"],
                item["value"], item["state"], tuple(item["evidence"]), uses,
                item["metrics"], item["status"], item["invalidation_reason"],
            )
        session = MeetingSession(
            meeting_id=payload["meeting_id"], nodes={node.node_id: node for node in manual.nodes},
            pending=list(payload["pending"]), final_node=payload["final_node"],
            task_inputs=payload["task_inputs"], expectations=payload["expectations"],
            outputs=outputs, shared_state=payload["shared_state"], events=payload["events"],
            state=payload["state"], external_requests=payload["external_requests"],
            receipts=payload["receipts"],
            segments={item["segment_id"]: TraceSegment(**item) for item in payload["segments"]},
            input_chunks=tuple(payload["input_chunks"]),
            execution_counts={key: int(value) for key, value in payload["execution_counts"].items()},
            agenda_card_version=payload["agenda_card_version"],
        )
        for ticket in session.external_requests:
            suffix = ticket.rsplit("-", 1)[-1]
            if suffix.isdigit():
                self._tickets = max(self._tickets, int(suffix))
        return session


@dataclass
class OwnershipRecord:
    scope: str
    owner: str
    version: int = 0


class OwnershipLedger:
    """Explicit old/new/basis/version transfer with no mutation on rejection."""

    def __init__(self) -> None:
        self._records: dict[str, OwnershipRecord] = {}
        self.events: list[dict[str, Any]] = []

    def register(self, scope: str, owner: str) -> OwnershipRecord:
        if not scope or not owner or scope in self._records:
            raise RuntimeStateError("invalid or duplicate ownership record")
        record = OwnershipRecord(scope, owner)
        self._records[scope] = record
        self.events.append({"event": "registered", "scope": scope, "owner": owner, "version": 0})
        return record

    def transfer(
        self, scope: str, *, old_owner: str, new_owner: str, basis: str, expected_version: int,
    ) -> OwnershipRecord:
        record = self._records[scope]
        if (
            record.owner != old_owner or record.version != expected_version
            or not new_owner or new_owner == old_owner or not basis
        ):
            raise RuntimeStateError("ownership transfer has a stale owner/version or incomplete basis")
        record.owner = new_owner
        record.version += 1
        self.events.append({
            "event": "transferred", "scope": scope, "old_owner": old_owner,
            "new_owner": new_owner, "basis": basis, "version": record.version,
        })
        return record


@dataclass
class ExpertResidency:
    meeting_id: str
    experience_id: str
    tier: str
    state: str = "active"
    compute_resident: bool = True
    seat_reserved: bool = True
    recover_ref: str = ""


class ResidencyManager:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], ExpertResidency] = {}

    def register(self, meeting_id: str, experience_id: str, tier: str, recover_ref: str) -> ExpertResidency:
        if tier not in {"meeting", "agenda", "immediate"}:
            raise RuntimeStateError("unknown residency tier")
        item = ExpertResidency(meeting_id, experience_id, tier, recover_ref=recover_ref)
        self._items[(meeting_id, experience_id)] = item
        return item

    def waiting_external(self, meeting_id: str, experience_id: str) -> ExpertResidency:
        item = self._items[(meeting_id, experience_id)]
        item.state = "waiting_external"
        item.compute_resident = False
        item.seat_reserved = True
        return item

    def end_agenda(self, meeting_id: str, experience_id: str, *, sealed: bool, has_downstream: bool) -> ExpertResidency:
        item = self._items[(meeting_id, experience_id)]
        if item.tier == "immediate" and sealed and not has_downstream:
            item.compute_resident = False
            item.seat_reserved = False
            item.state = "released"
        return item

    def swap_out(self, meeting_id: str, experience_id: str, *, sealed: bool) -> ExpertResidency:
        item = self._items[(meeting_id, experience_id)]
        if not sealed or not item.recover_ref:
            raise RuntimeStateError("unsealed trace or missing recover_ref cannot be swapped")
        item.state = "swapped"
        item.compute_resident = False
        item.seat_reserved = False
        return item


@dataclass
class WorldState:
    state: tuple[float, ...]
    version: int = 0
    step: int = 0
    checkpoints: dict[int, tuple[float, ...]] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def rollout(self, transition, steps: int) -> tuple[float, ...]:
        if steps <= 0:
            raise RuntimeStateError("rollout steps must be positive")
        self.checkpoints[self.step] = tuple(self.state)
        for _ in range(steps):
            updated = tuple(float(value) for value in transition(self.state))
            if len(updated) != len(self.state):
                raise RuntimeStateError("world transition changed state shape")
            self.step += 1
            self.version += 1
            self.state = updated
            self.checkpoints[self.step] = tuple(updated)
            self.events.append({"event": "rollout", "step": self.step, "version": self.version})
        return self.state

    def rollback(self, step: int) -> None:
        if step not in self.checkpoints:
            raise RuntimeStateError("unknown world checkpoint")
        self.state = tuple(self.checkpoints[step])
        self.step = step
        self.version += 1
        self.events.append({"event": "rollback", "step": step, "version": self.version})
