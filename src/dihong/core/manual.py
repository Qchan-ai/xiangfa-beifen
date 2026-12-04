"""Versioned execution manuals with model-driven, quality-gated plan changes."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from dihong.core.contracts import ContractError, KnowledgeCatalog, KnowledgeRef
from dihong.core.meeting import AgendaNode, MeetingResult, QualityGateError, ShortMeeting


class ManualError(RuntimeError):
    pass


@dataclass
class ExecutionManual:
    """Serializable instructions, not a model-expert object or a permanent pipeline."""

    manual_id: str
    version: int
    parent_version: int
    nodes: tuple[AgendaNode, ...]
    final_node: str
    created_by: str
    reason: str

    def __post_init__(self) -> None:
        if not self.manual_id or self.version < 1 or self.parent_version < 0:
            raise ManualError("manual identity and versions are invalid")
        if self.parent_version >= self.version:
            raise ManualError("parent version must precede the manual version")
        identifiers = [node.node_id for node in self.nodes]
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ManualError("manual nodes must be non-empty and unique")
        if self.final_node not in identifiers:
            raise ManualError("manual final node is missing")
        if not self.created_by or not self.reason:
            raise ManualError("every manual revision requires an author and a reason")
        object.__setattr__(self, "nodes", tuple(self.nodes))

    @property
    def reference(self) -> str:
        return f"{self.manual_id}@{self.version}"

    @property
    def signature(self) -> str:
        payload = {"nodes": [asdict(node) for node in self.nodes], "final_node": self.final_node}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def knowledge_versions(self) -> dict[str, str]:
        return {
            ref.knowledge_id: ref.version
            for node in self.nodes
            for ref in node.package.contract.knowledge_refs
        }

    def to_dict(self) -> dict[str, Any]:
        document = asdict(self)
        document["reference"] = self.reference
        document["signature"] = self.signature
        return document


@dataclass(frozen=True)
class ValidationCase:
    case_id: str
    inputs: Mapping[str, Any]
    expectations: Mapping[str, Mapping[str, Any]]
    quality_fn: Callable[[MeetingResult], float] | None = None

    def quality(self, result: MeetingResult) -> float:
        score = 1.0 if self.quality_fn is None else float(self.quality_fn(result))
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ManualError("case quality scores must be finite and within [0, 1]")
        return score


@dataclass(frozen=True)
class ManualEvaluation:
    manual_id: str
    version: int
    signature: str
    passed: bool
    quality: float
    cost: float
    knowledge_versions: dict[str, str]
    case_results: tuple[dict[str, Any], ...]
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ManualDecision:
    action: str
    manual_id: str
    active_version: int
    candidate_version: int
    baseline_evaluation: ManualEvaluation
    candidate_evaluation: ManualEvaluation | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ManualRegistry:
    """Immutable version history plus one current pointer; promotion is never implicit."""

    def __init__(self) -> None:
        self._manuals: dict[tuple[str, int], ExecutionManual] = {}
        self._states: dict[tuple[str, int], str] = {}
        self._current: dict[str, int] = {}
        self._lock = threading.RLock()

    def register_initial(self, manual: ExecutionManual) -> ExecutionManual:
        with self._lock:
            if manual.version != 1 or manual.parent_version != 0 or manual.manual_id in self._current:
                raise ManualError("initial manual must be version 1 with no existing identity")
            stored = copy.deepcopy(manual)
            key = (stored.manual_id, 1)
            self._manuals[key] = stored
            self._states[key] = "active"
            self._current[stored.manual_id] = 1
            return copy.deepcopy(stored)

    def get(self, manual_id: str, version: int) -> ExecutionManual:
        with self._lock:
            try:
                return copy.deepcopy(self._manuals[(manual_id, version)])
            except KeyError as exc:
                raise ManualError(f"unknown manual version: {manual_id}@{version}") from exc

    def current(self, manual_id: str) -> ExecutionManual:
        with self._lock:
            if manual_id not in self._current:
                raise ManualError(f"unknown manual: {manual_id}")
            return self.get(manual_id, self._current[manual_id])

    def get_active(self, manual_id: str) -> ExecutionManual:
        manual = self.current(manual_id)
        if self.status(manual_id, manual.version) != "active":
            raise ManualError(f"manual {manual.reference} requires recheck before use")
        return manual

    def submit(self, draft: ExecutionManual) -> ExecutionManual:
        with self._lock:
            current = self.current(draft.manual_id)
            versions = [version for identity, version in self._manuals if identity == draft.manual_id]
            candidate = copy.deepcopy(draft)
            candidate = replace(
                candidate,
                version=max(versions) + 1,
                parent_version=current.version,
            )
            key = (candidate.manual_id, candidate.version)
            self._manuals[key] = candidate
            self._states[key] = "candidate"
            return copy.deepcopy(candidate)

    def reject(self, candidate: ExecutionManual, _reason: str) -> None:
        with self._lock:
            key = (candidate.manual_id, candidate.version)
            if self._states.get(key) != "candidate":
                raise ManualError("only a candidate can be rejected")
            self._states[key] = "rejected"

    def promote_validated(self, candidate: ExecutionManual, evaluation: ManualEvaluation) -> None:
        with self._lock:
            key = (candidate.manual_id, candidate.version)
            if self._states.get(key) != "candidate":
                raise ManualError("only a submitted candidate can be promoted")
            if not evaluation.passed or evaluation.signature != candidate.signature:
                raise ManualError("promotion requires a passing evaluation of the exact manual content")
            current_version = self._current[candidate.manual_id]
            if candidate.parent_version != current_version:
                raise ManualError("candidate parent is stale")
            self._states[(candidate.manual_id, current_version)] = "superseded"
            self._states[key] = "active"
            self._current[candidate.manual_id] = candidate.version

    def mark_needs_recheck(self, manual_id: str, _reason: str) -> None:
        with self._lock:
            version = self._current[manual_id]
            self._states[(manual_id, version)] = "needs_recheck"

    def status(self, manual_id: str, version: int) -> str:
        with self._lock:
            return self._states[(manual_id, version)]


class ManualValidator:
    """Run every case through the real ShortMeeting; logical cost is not wall-clock speed."""

    def __init__(self, catalog: KnowledgeCatalog, executor=None) -> None:
        self.catalog = catalog
        self.executor = executor

    def evaluate(
        self, manual: ExecutionManual, cases: Sequence[ValidationCase]
    ) -> ManualEvaluation:
        versions_before = self.catalog.version_vector()
        results: list[dict[str, Any]] = []
        qualities: list[float] = []
        costs: list[float] = []
        errors: list[str] = []
        if not cases:
            errors.append("manual evaluation requires at least one task case")
        else:
            for case in cases:
                try:
                    missing = [
                        node.node_id for node in manual.nodes if node.node_id not in case.expectations
                    ]
                    if missing:
                        raise ManualError(f"missing independent expectations for nodes: {missing}")
                    meeting = ShortMeeting(
                        self.catalog, executor=self.executor, agenda_card_version=manual.reference
                    ).run(
                        f"validate-{manual.reference}-{case.case_id}",
                        manual.nodes,
                        manual.final_node,
                        task_inputs=case.inputs,
                        expectations=case.expectations,
                    )
                    quality = case.quality(meeting)
                    cost = float(len(meeting.order))
                    results.append(
                        {
                            "case_id": case.case_id,
                            "quality": quality,
                            "operator_calls": cost,
                            "order": meeting.order,
                            "final_value": meeting.final_value,
                            "result": meeting.to_dict(),
                        }
                    )
                    qualities.append(quality)
                    costs.append(cost)
                except (ContractError, ManualError, QualityGateError, KeyError, TypeError, ValueError) as exc:
                    error = f"{case.case_id}: {type(exc).__name__}: {exc}"
                    errors.append(error)
                    results.append({"case_id": case.case_id, "error": error})
        versions_after = self.catalog.version_vector()
        if versions_after != versions_before:
            errors.append("knowledge versions changed during manual evaluation")
        passed = not errors and len(results) == len(cases) and len(qualities) == len(cases)
        error = " | ".join(errors)
        return ManualEvaluation(
            manual_id=manual.manual_id,
            version=manual.version,
            signature=manual.signature,
            passed=passed,
            quality=min(qualities) if passed else 0.0,
            cost=sum(costs) / len(costs) if passed else math.inf,
            knowledge_versions=versions_after,
            case_results=tuple(results),
            error=error,
        )


@dataclass(frozen=True)
class PromotionPolicy:
    minimum_quality: float = 1.0
    quality_tolerance: float = 0.0
    maximum_cost: float | None = None

    def verdict(
        self,
        baseline: ManualEvaluation,
        candidate: ManualEvaluation,
        allow_non_improvement: bool = False,
    ) -> tuple[bool, str]:
        tolerance = self.quality_tolerance
        if not candidate.passed:
            return False, "candidate failed real task validation"
        if candidate.quality + tolerance < self.minimum_quality:
            return False, "candidate is below the explicit quality floor"
        if not math.isfinite(candidate.cost):
            return False, "candidate cost is not finite"
        if self.maximum_cost is not None and candidate.cost > self.maximum_cost:
            return False, "candidate exceeds the explicit cost ceiling"
        if allow_non_improvement:
            return True, "explicit rollback passed fresh validation"
        if not baseline.passed:
            return True, "candidate repairs a baseline that no longer passes"
        if candidate.quality + tolerance < baseline.quality:
            return False, "quality degradation is forbidden"
        if candidate.quality > baseline.quality + tolerance:
            return True, "candidate improves task quality"
        if candidate.cost < baseline.cost - tolerance:
            return True, "candidate lowers logical operator cost without lowering quality"
        return False, "candidate demonstrates no quality or logical-cost improvement"


class ManualGovernor:
    def __init__(
        self,
        registry: ManualRegistry,
        validator: ManualValidator,
        policy: PromotionPolicy,
    ) -> None:
        self.registry = registry
        self.validator = validator
        self.policy = policy
        self._lock = threading.RLock()

    @staticmethod
    def _check_online_parameter_boundary(baseline: ExecutionManual, draft: ExecutionManual) -> None:
        before = {node.node_id: node.package for node in baseline.nodes}
        for node in draft.nodes:
            if node.node_id not in before:
                forbidden = set(node.package.parameters) - set(node.package.contract.online_mutable)
                if forbidden:
                    raise ManualError(
                        "a new online node cannot introduce expert parameters under a fresh identity: "
                        + ",".join(sorted(forbidden))
                    )
                continue
            previous = before[node.node_id]
            allowed = set(previous.contract.online_mutable)
            keys = set(previous.parameters) | set(node.package.parameters)
            changed = {
                key for key in keys
                if previous.parameters.get(key) != node.package.parameters.get(key)
            }
            forbidden = changed - allowed
            if forbidden:
                raise ManualError(
                    "online planning cannot change expert or knowledge parameters: "
                    + ",".join(sorted(forbidden))
                )

    def improve(
        self,
        manual_id: str,
        cases: Sequence[ValidationCase],
        proposer: Callable[[ExecutionManual, ManualEvaluation], ExecutionManual | None],
    ) -> ManualDecision:
        with self._lock:
            baseline_manual = self.registry.current(manual_id)
            baseline = self.validator.evaluate(baseline_manual, cases)
            draft = proposer(copy.deepcopy(baseline_manual), baseline)
            if draft is None:
                return ManualDecision(
                    "no_change", manual_id, baseline_manual.version, baseline_manual.version, baseline, None,
                    "planner found no candidate",
                )
            if not isinstance(draft, ExecutionManual) or draft.manual_id != manual_id:
                raise ManualError("proposer returned an invalid manual identity")
            self._check_online_parameter_boundary(baseline_manual, draft)
            candidate = self.registry.submit(draft)
            evaluation = self.validator.evaluate(candidate, cases)
            return self.promote(candidate, evaluation, baseline)

    def promote(
        self,
        candidate: ExecutionManual,
        candidate_evaluation: ManualEvaluation,
        baseline_evaluation: ManualEvaluation,
        allow_non_improvement: bool = False,
        action: str = "promoted",
    ) -> ManualDecision:
        current_versions = self.validator.catalog.version_vector()
        if (
            candidate_evaluation.knowledge_versions != current_versions
            or baseline_evaluation.knowledge_versions != current_versions
        ):
            self.registry.reject(candidate, "knowledge changed before promotion")
            raise ManualError("knowledge changed between validation and promotion; candidate rejected")
        accepted, reason = self.policy.verdict(
            baseline_evaluation, candidate_evaluation, allow_non_improvement=allow_non_improvement
        )
        if not accepted:
            self.registry.reject(candidate, reason)
            return ManualDecision(
                "rejected",
                candidate.manual_id,
                self.registry.current(candidate.manual_id).version,
                candidate.version,
                baseline_evaluation,
                candidate_evaluation,
                reason,
            )
        self.registry.promote_validated(candidate, candidate_evaluation)
        return ManualDecision(
            action,
            candidate.manual_id,
            candidate.version,
            candidate.version,
            baseline_evaluation,
            candidate_evaluation,
            reason,
        )

    def rollback(
        self, manual_id: str, target_version: int, cases: Sequence[ValidationCase]
    ) -> ManualDecision:
        with self._lock:
            baseline_manual = self.registry.current(manual_id)
            target = self.registry.get(manual_id, target_version)
            draft = copy.deepcopy(target)
            draft = replace(
                draft,
                created_by="explicit_rollback",
                reason=f"revalidate and restore content from {manual_id}@{target_version}",
            )
            candidate = self.registry.submit(draft)
            baseline = self.validator.evaluate(baseline_manual, cases)
            evaluation = self.validator.evaluate(candidate, cases)
            return self.promote(
                candidate,
                evaluation,
                baseline,
                allow_non_improvement=True,
                action="rolled_back",
            )

    def recheck_knowledge(self, knowledge_id: str, current_version: str) -> list[str]:
        changed: list[str] = []
        for manual_id in sorted(self.registry._current):
            manual = self.registry.current(manual_id)
            if manual.knowledge_versions.get(knowledge_id) not in {None, current_version}:
                self.registry.mark_needs_recheck(
                    manual_id, f"knowledge {knowledge_id} changed to {current_version}"
                )
                changed.append(manual_id)
        return changed

    def run_active(
        self,
        meeting_id: str,
        manual_id: str,
        task_inputs: Mapping[str, Any],
        expectations: Mapping[str, Mapping[str, Any]],
    ) -> MeetingResult:
        manual = self.registry.get_active(manual_id)
        return ShortMeeting(
            self.validator.catalog, agenda_card_version=manual.reference
        ).run(
            meeting_id,
            manual.nodes,
            manual.final_node,
            task_inputs=task_inputs,
            expectations=expectations,
        )


class NativeManualPlanner:
    """A native heuristic proposer; any model callback may submit other manual content."""

    def __call__(
        self, manual: ExecutionManual, _baseline: ManualEvaluation | None
    ) -> ExecutionManual | None:
        draft = copy.deepcopy(manual)
        by_id = {node.node_id: node for node in draft.nodes}
        for node in by_id.values():
            contract = node.package.contract
            parameters = node.package.parameters
            if (
                contract.operator != "affine_delta"
                or contract.knowledge_refs
                or contract.writes != "R"
                or len(contract.depends_on) != 1
                or node.node_id == draft.final_node
                or any(float(value) != 0.0 for value in parameters.get("weights", ()))
                or any(float(value) != 0.0 for value in parameters.get("bias", ()))
            ):
                continue
            removed = node.node_id
            replacement = contract.depends_on[0]
            remaining = [candidate for candidate in draft.nodes if candidate.node_id != removed]
            for candidate in remaining:
                candidate.inputs = self._rewrite_reference(candidate.inputs, removed, replacement)
                dependencies = tuple(
                    replacement if dependency == removed else dependency
                    for dependency in candidate.package.contract.depends_on
                )
                dependencies = tuple(dict.fromkeys(dependencies))
                if dependencies != candidate.package.contract.depends_on:
                    candidate.package.contract = replace(
                        candidate.package.contract,
                        version=str(int(candidate.package.contract.version) + 1),
                        depends_on=dependencies,
                    )
                    candidate.depends_on = dependencies
            return replace(
                draft,
                nodes=tuple(remaining),
                created_by="native_manual_planner",
                reason=f"remove zero-effect node {removed} and rewire through {replacement}",
            )
        return None

    @classmethod
    def _rewrite_reference(cls, value: Any, removed: str, replacement: str) -> Any:
        if isinstance(value, Mapping):
            rewritten = {
                key: cls._rewrite_reference(item, removed, replacement) for key, item in value.items()
            }
            if rewritten.get("$from") == removed:
                rewritten["$from"] = replacement
            return rewritten
        if isinstance(value, list):
            return [cls._rewrite_reference(item, removed, replacement) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._rewrite_reference(item, removed, replacement) for item in value)
        return value
