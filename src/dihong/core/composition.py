"""Dihong's own experience/knowledge parameters and composite experts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_EXPERIENCE_CAP = 4_000_000
DEFAULT_KNOWLEDGE_CAP = 1_000_000


class CompositionError(ValueError):
    pass


def parameter_count(value: Any) -> int:
    if isinstance(value, bool) or value is None or isinstance(value, (str, bytes)):
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, Mapping):
        return sum(parameter_count(item) for item in value.values())
    if isinstance(value, Sequence):
        return sum(parameter_count(item) for item in value)
    raise CompositionError(f"unsupported parameter payload: {type(value).__name__}")


def _finite(values: Sequence[float]) -> tuple[float, ...]:
    result = tuple(float(value) for value in values)
    if not result or any(not math.isfinite(value) for value in result):
        raise CompositionError("parameter values must be non-empty and finite")
    return result


def _shape_size(shape: Sequence[int]) -> int:
    if not shape or any(isinstance(dim, bool) or int(dim) <= 0 for dim in shape):
        raise CompositionError("shape dimensions must be positive")
    return math.prod(int(dim) for dim in shape)


@dataclass(frozen=True)
class ParameterSlice:
    slice_id: str
    source_ref: str
    natural_boundary: str
    shape: tuple[int, ...]
    dtype: str
    values: tuple[float, ...]
    version: str = "v1"
    cap_target: int = DEFAULT_EXPERIENCE_CAP
    cap_exception: str = ""
    parents: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not all((self.slice_id, self.source_ref, self.natural_boundary, self.dtype, self.version)):
            raise CompositionError("a parameter slice needs identity, source, natural boundary, dtype and version")
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        object.__setattr__(self, "values", _finite(self.values))
        object.__setattr__(self, "parents", tuple(self.parents))
        if _shape_size(self.shape) != len(self.values):
            raise CompositionError("shape and parameter payload differ")
        if self.cap_target <= 0:
            raise CompositionError("cap target must be positive")
        if self.parameter_count > self.cap_target and not self.cap_exception:
            raise CompositionError("a natural structure above the soft cap needs an explicit exception record")

    @property
    def parameter_count(self) -> int:
        return len(self.values)

    @property
    def reference(self) -> str:
        return f"{self.slice_id}@{self.version}"

    def metadata(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "source_ref": self.source_ref,
            "natural_boundary": self.natural_boundary,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "version": self.version,
            "parameter_count": self.parameter_count,
            "cap_target": self.cap_target,
            "cap_exception": self.cap_exception,
            "parents": list(self.parents),
        }


@dataclass(frozen=True)
class KnowledgeEntry:
    entry_id: str
    title: str
    summary: str
    parameter: ParameterSlice
    domains: tuple[str, ...]
    relations: tuple[str, ...] = field(default_factory=tuple)
    status: str = "active"
    supersedes: str = ""

    def __post_init__(self) -> None:
        if not all((self.entry_id, self.title, self.summary)) or not self.domains:
            raise CompositionError("encyclopedia knowledge needs identity, semantics and domains")
        object.__setattr__(self, "domains", tuple(self.domains))
        object.__setattr__(self, "relations", tuple(self.relations))
        if self.status not in {"active", "superseded"}:
            raise CompositionError("knowledge status must be active or superseded")
        if self.parameter.cap_target > DEFAULT_KNOWLEDGE_CAP:
            raise CompositionError("encyclopedia entries use the 1M soft cap")

    @property
    def reference(self) -> str:
        return f"{self.entry_id}@{self.parameter.version}"

    @property
    def parameter_count(self) -> int:
        return self.parameter.parameter_count

    @property
    def content_hash(self) -> str:
        payload = {
            "entry_id": self.entry_id,
            "title": self.title,
            "summary": self.summary,
            "parameter": self.parameter.metadata(),
            "values": list(self.parameter.values),
            "domains": list(self.domains),
            "relations": list(self.relations),
            "supersedes": self.supersedes,
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self, include_parameters: bool = True) -> dict[str, Any]:
        document = {
            "entry_id": self.entry_id,
            "title": self.title,
            "summary": self.summary,
            "reference": self.reference,
            "domains": list(self.domains),
            "relations": list(self.relations),
            "status": self.status,
            "supersedes": self.supersedes,
            "content_hash": self.content_hash,
            "parameter": self.parameter.metadata(),
        }
        if include_parameters:
            document["values"] = list(self.parameter.values)
        return document


class KnowledgeLibrary:
    """Versioned encyclopedia entries; runtime counters never enter the entries."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], KnowledgeEntry] = {}
        self._latest: dict[str, str] = {}

    def register(self, entry: KnowledgeEntry) -> KnowledgeEntry:
        if entry.status != "active":
            raise CompositionError("only active entries can be registered as new versions")
        key = (entry.entry_id, entry.parameter.version)
        if key in self._entries:
            raise CompositionError("duplicate knowledge version")
        latest = self._latest.get(entry.entry_id)
        if entry.supersedes:
            if latest != entry.supersedes:
                raise CompositionError("a knowledge version must supersede the current version")
            old = self._entries[(entry.entry_id, entry.supersedes)]
            self._entries[key] = entry
            self._entries[(entry.entry_id, entry.supersedes)] = KnowledgeEntry(
                old.entry_id, old.title, old.summary, old.parameter, old.domains,
                old.relations, "superseded", old.supersedes,
            )
        elif latest is not None:
            raise CompositionError("a newer knowledge version must declare supersession")
        else:
            self._entries[key] = entry
        self._latest[entry.entry_id] = entry.parameter.version
        return entry

    def get(self, entry_id: str, version: str | None = None, *, historical: bool = False) -> KnowledgeEntry:
        selected = version or self._latest.get(entry_id)
        if selected is None or (entry_id, selected) not in self._entries:
            raise CompositionError(f"unknown knowledge: {entry_id}")
        entry = self._entries[(entry_id, selected)]
        if not historical and (entry.status != "active" or self._latest[entry_id] != selected):
            raise CompositionError("stale knowledge requires recheck")
        return entry

    def current_version(self, entry_id: str) -> str:
        if entry_id not in self._latest:
            raise CompositionError(f"unknown knowledge: {entry_id}")
        return self._latest[entry_id]

    def search(self, query: str) -> tuple[KnowledgeEntry, ...]:
        terms = tuple(term for term in query.lower().split() if term)
        matches = []
        for (entry_id, version), entry in self._entries.items():
            if self._latest.get(entry_id) != version or entry.status != "active":
                continue
            text = f"{entry.title} {entry.summary}".lower()
            if terms and all(term in text for term in terms):
                matches.append(entry)
        return tuple(sorted(matches, key=lambda entry: entry.entry_id))

    def validate_relations(self) -> None:
        for entry in self._entries.values():
            for relation in entry.relations:
                if ":" not in relation:
                    raise CompositionError("relations use kind:entry_id")
                _, target = relation.split(":", 1)
                if target not in self._latest:
                    raise CompositionError(f"missing semantic relation target: {target}")

    def version_vector(self) -> dict[str, str]:
        return dict(sorted(self._latest.items()))


@dataclass(frozen=True)
class ExperienceSlice:
    experience_id: str
    skill: str
    source_ref: str
    natural_boundary: str
    parameters: Mapping[str, Any]
    version: str = "v1"
    cap_target: int = DEFAULT_EXPERIENCE_CAP
    cap_exception: str = ""
    allowed_operators: tuple[str, ...] = ("affine_shared_v1",)

    def __post_init__(self) -> None:
        if not all((self.experience_id, self.skill, self.source_ref, self.natural_boundary, self.version)):
            raise CompositionError("experience needs identity, source and natural boundary")
        if parameter_count(self.parameters) <= 0:
            raise CompositionError("experience parameters must be non-empty")
        if self.parameter_count > self.cap_target and not self.cap_exception:
            raise CompositionError("an experience above the soft cap needs an explicit exception record")
        object.__setattr__(self, "allowed_operators", tuple(self.allowed_operators))

    @property
    def parameter_count(self) -> int:
        return parameter_count(self.parameters)

    @property
    def reference(self) -> str:
        return f"{self.experience_id}@{self.version}"


@dataclass(frozen=True)
class CompositeResult:
    delta: tuple[float, ...]
    state: tuple[float, ...]
    evidence: tuple[str, ...]
    experience_reference: str
    knowledge_references: tuple[str, ...]
    experience_parameters: int
    referenced_knowledge_parameters: int
    unique_resident_parameters: int

    @property
    def effective_parameters(self) -> int:
        return self.experience_parameters + self.referenced_knowledge_parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta": list(self.delta),
            "state": list(self.state),
            "evidence": list(self.evidence),
            "experience_reference": self.experience_reference,
            "knowledge_references": list(self.knowledge_references),
            "experience_parameters": self.experience_parameters,
            "referenced_knowledge_parameters": self.referenced_knowledge_parameters,
            "unique_resident_parameters": self.unique_resident_parameters,
            "effective_parameters": self.effective_parameters,
        }


@dataclass(frozen=True)
class CompositeExpert:
    experience: ExperienceSlice
    knowledge: tuple[KnowledgeEntry, ...]
    operator: str = "affine_shared_v1"

    def __post_init__(self) -> None:
        if self.operator not in self.experience.allowed_operators:
            raise CompositionError("experience does not allow this shared operator")
        identifiers = [entry.reference for entry in self.knowledge]
        if len(set(identifiers)) != len(identifiers):
            raise CompositionError("a composite expert cannot bind duplicate knowledge versions")

    @property
    def referenced_knowledge_parameters(self) -> int:
        return sum(entry.parameter_count for entry in self.knowledge)

    @property
    def unique_resident_parameters(self) -> int:
        unique = {(entry.entry_id, entry.parameter.version): entry.parameter_count for entry in self.knowledge}
        return sum(unique.values())

    def forward(self, vector: Sequence[float], *, domain: str) -> CompositeResult:
        if self.operator != "affine_shared_v1":
            raise CompositionError(f"unknown composite operator: {self.operator}")
        inputs = _finite(vector)
        weights = _finite(self.experience.parameters.get("weights", ()))
        bias = _finite(self.experience.parameters.get("bias", ()))
        gates = self.experience.parameters.get("knowledge_gates", {})
        size = len(inputs)
        if len(weights) != size * size or len(bias) != size:
            raise CompositionError("experience and input dimensions differ")
        delta = [
            math.fsum(weights[row * size + column] * inputs[column] for column in range(size))
            + bias[row]
            for row in range(size)
        ]
        evidence = []
        for entry in self.knowledge:
            if domain not in entry.domains:
                raise CompositionError(f"knowledge {entry.reference} is not applicable to {domain}")
            if entry.status != "active":
                raise CompositionError("inactive knowledge cannot participate")
            values = entry.parameter.values
            if len(values) != size:
                raise CompositionError("knowledge and hidden dimensions differ")
            gate = float(gates.get(entry.entry_id, 0.0))
            if not math.isfinite(gate):
                raise CompositionError("knowledge gates must be finite")
            for index, value in enumerate(values):
                delta[index] += gate * value
            evidence.append(f"evidence://{entry.entry_id}/{entry.parameter.version}/operator/{self.operator}")
        state = tuple(inputs[index] + delta[index] for index in range(size))
        return CompositeResult(
            tuple(delta), state, tuple(evidence), self.experience.reference,
            tuple(entry.reference for entry in self.knowledge), self.experience.parameter_count,
            self.referenced_knowledge_parameters, self.unique_resident_parameters,
        )


class ExpertFactory:
    def __init__(self, knowledge: KnowledgeLibrary) -> None:
        self.knowledge = knowledge
        self._experience: dict[str, ExperienceSlice] = {}

    def register_experience(self, experience: ExperienceSlice) -> None:
        key = experience.reference
        if key in self._experience:
            raise CompositionError("duplicate experience version")
        self._experience[key] = experience

    def compose(
        self, experience: ExperienceSlice, knowledge_refs: Sequence[str], *, operator: str = "affine_shared_v1"
    ) -> CompositeExpert:
        entries = []
        for reference in knowledge_refs:
            entry_id, separator, version = reference.partition("@")
            if not entry_id:
                raise CompositionError("knowledge references require an entry id")
            entries.append(self.knowledge.get(entry_id, version if separator else None))
        return CompositeExpert(experience, tuple(entries), operator)


def partition_rows(
    source: ParameterSlice,
    *,
    max_parameters: int = DEFAULT_EXPERIENCE_CAP,
    cap_exception: str = "",
) -> tuple[ParameterSlice, ...]:
    """Split only at complete row boundaries and support exact reconstruction."""

    if len(source.shape) != 2:
        raise CompositionError("row partitioning requires a matrix")
    rows, columns = source.shape
    if max_parameters <= 0:
        raise CompositionError("max parameters must be positive")
    rows_per_slice = max(1, max_parameters // columns)
    output = []
    for start in range(0, rows, rows_per_slice):
        stop = min(rows, start + rows_per_slice)
        values = source.values[start * columns: stop * columns]
        output.append(ParameterSlice(
            f"{source.slice_id}.rows-{start}-{stop}", source.source_ref,
            f"{source.natural_boundary}/rows[{start}:{stop}]", (stop - start, columns),
            source.dtype, values, source.version, max_parameters, cap_exception, (source.reference,),
        ))
    return tuple(output)


def reconstruct_rows(parts: Sequence[ParameterSlice]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if not parts:
        raise CompositionError("reconstruction needs slices")
    columns = parts[0].shape[1] if len(parts[0].shape) == 2 else 0
    if not columns:
        raise CompositionError("reconstruction requires matrix rows")
    values: list[float] = []
    rows = 0
    for part in parts:
        if len(part.shape) != 2 or part.shape[1] != columns:
            raise CompositionError("row slices have incompatible shapes")
        rows += part.shape[0]
        values.extend(part.values)
    return (rows, columns), tuple(values)


def import_parameter_slice(path: str | Path, *, natural_boundary: str, cap_exception: str = "") -> ParameterSlice:
    """Offline parameter-only import; no source model object is constructed or executed."""

    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return ParameterSlice(
        document["slice_id"], document["source_ref"], natural_boundary,
        tuple(document["shape"]), document["dtype"], tuple(document["values"]),
        document.get("version", "v1"), int(document.get("cap_target", DEFAULT_EXPERIENCE_CAP)),
        cap_exception or document.get("cap_exception", ""), tuple(document.get("parents", ())),
    )
