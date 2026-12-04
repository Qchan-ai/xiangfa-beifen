"""Offline training, replay and rollback for Dihong's own parameters."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from dihong.core.composition import CompositeExpert, ExperienceSlice
from dihong.core.planner import NativePlannerModel


class TrainingError(ValueError):
    pass


@dataclass(frozen=True)
class PlannerTrace:
    features: Mapping[str, float]
    target_action: str
    quality: float
    knowledge_versions: Mapping[str, str]


def planner_gradient(
    model: NativePlannerModel, features: Mapping[str, float], target_action: str
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Softmax cross-entropy gradient; this function does not update parameters."""

    if target_action not in model.actions:
        raise TrainingError("unknown target planner action")
    probabilities = model.forward_features(features)
    target = model.actions.index(target_action)
    vector = tuple(float(features[name]) for name in model.feature_names)
    delta = [value - (1.0 if index == target else 0.0) for index, value in enumerate(probabilities)]
    weights = tuple(
        delta[action] * vector[feature]
        for action in range(len(model.actions))
        for feature in range(len(vector))
    )
    return weights, tuple(delta)


def experience_gradient(
    expert: CompositeExpert, vector: Sequence[float], domain: str, expected_state: Sequence[float]
) -> dict[str, Any]:
    """MSE gradient for knowledge-use experience; this function does not update parameters."""

    result = expert.forward(vector, domain=domain)
    expected = tuple(float(value) for value in expected_state)
    if len(expected) != len(result.state):
        raise TrainingError("expected state shape differs")
    size = len(expected)
    errors = [2.0 * (result.state[index] - expected[index]) / size for index in range(size)]
    inputs = tuple(float(value) for value in vector)
    weights = tuple(errors[row] * inputs[column] for row in range(size) for column in range(size))
    gates = {}
    for entry in expert.knowledge:
        gates[entry.entry_id] = math.fsum(
            errors[index] * entry.parameter.values[index] for index in range(size)
        )
    return {"weights": weights, "bias": tuple(errors), "knowledge_gates": gates}


def train_planner_offline(
    model: NativePlannerModel, traces: Sequence[PlannerTrace], *, learning_rate: float, version: str
) -> NativePlannerModel:
    """Offline only. Callers must separately validate and promote the returned candidate."""

    if not traces or learning_rate <= 0.0:
        raise TrainingError("offline planner training requires traces and positive learning rate")
    grad_w = [0.0] * (len(model.actions) * len(model.feature_names))
    grad_b = [0.0] * len(model.actions)
    for trace in traces:
        if trace.quality < 1.0:
            raise TrainingError("quality-failed traces cannot teach planner promotion")
        weights, bias = planner_gradient(model, trace.features, trace.target_action)
        for index, value in enumerate(weights):
            grad_w[index] += value / len(traces)
        for index, value in enumerate(bias):
            grad_b[index] += value / len(traces)
    parameters = copy.deepcopy(dict(model.experience.parameters))
    parameters["weights"] = tuple(
        float(value) - learning_rate * gradient
        for value, gradient in zip(parameters["weights"], grad_w, strict=True)
    )
    parameters["bias"] = tuple(
        float(value) - learning_rate * gradient
        for value, gradient in zip(parameters["bias"], grad_b, strict=True)
    )
    experience = ExperienceSlice(
        model.experience.experience_id, model.experience.skill, "offline-training",
        model.experience.natural_boundary, parameters, version,
        model.experience.cap_target, model.experience.cap_exception, model.experience.allowed_operators,
    )
    return NativePlannerModel(
        experience, feature_names=model.feature_names, actions=model.actions, knowledge=model.knowledge
    )


def train_experience_offline(
    expert: CompositeExpert,
    samples: Sequence[tuple[Sequence[float], str, Sequence[float]]],
    *,
    learning_rate: float,
    version: str,
) -> ExperienceSlice:
    """Train knowledge-use experience with knowledge parameters frozen."""

    if not samples or learning_rate <= 0.0:
        raise TrainingError("experience training requires samples and positive learning rate")
    aggregate: dict[str, list[float]] = {"weights": [], "bias": []}
    gate_totals: dict[str, list[float]] = {}
    for vector, domain, expected in samples:
        gradient = experience_gradient(expert, vector, domain, expected)
        for key in ("weights", "bias"):
            values = gradient[key]
            if key not in aggregate or not aggregate[key]:
                aggregate[key] = [0.0] * len(values)
            for index, value in enumerate(values):
                aggregate[key][index] += value / len(samples)
        for key, value in gradient["knowledge_gates"].items():
            gate_totals.setdefault(key, [0.0])
            gate_totals[key][0] += value / len(samples)
    parameters = copy.deepcopy(dict(expert.experience.parameters))
    for key in ("weights", "bias"):
        parameters[key] = tuple(
            float(value) - learning_rate * gradient
            for value, gradient in zip(parameters[key], aggregate[key], strict=True)
        )
    gates = dict(parameters.get("knowledge_gates", {}))
    for key, values in gate_totals.items():
        gates[key] = float(gates.get(key, 0.0)) - learning_rate * values[0]
    parameters["knowledge_gates"] = gates
    return ExperienceSlice(
        expert.experience.experience_id, expert.experience.skill, "offline-training",
        expert.experience.natural_boundary, parameters, version,
        expert.experience.cap_target, expert.experience.cap_exception, expert.experience.allowed_operators,
    )


@dataclass(frozen=True)
class TrainingVersion:
    version: int
    parent_version: int
    experience: ExperienceSlice
    reason: str


class TrainingRegistry:
    """Versioned offline promotion; online meetings never call this registry implicitly."""

    def __init__(self) -> None:
        self._history: dict[tuple[str, int], TrainingVersion] = {}
        self._current: dict[str, int] = {}

    def register(self, experience: ExperienceSlice) -> None:
        if experience.experience_id in self._current:
            raise TrainingError("duplicate training identity")
        self._history[(experience.experience_id, 1)] = TrainingVersion(1, 0, experience, "initial")
        self._current[experience.experience_id] = 1

    def current(self, experience_id: str) -> ExperienceSlice:
        return self._history[(experience_id, self._current[experience_id])].experience

    @staticmethod
    def _evaluate(
        experience: ExperienceSlice,
        evaluators: Sequence[Callable[[ExperienceSlice], float]],
    ) -> tuple[bool, float, tuple[str, ...]]:
        if not evaluators:
            return False, 0.0, ("no evaluators",)
        qualities = []
        errors = []
        for evaluator in evaluators:
            try:
                quality = float(evaluator(experience))
                if not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
                    raise TrainingError("quality outside [0,1]")
                qualities.append(quality)
            except (ArithmeticError, TypeError, ValueError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        passed = not errors and len(qualities) == len(evaluators)
        return passed, min(qualities) if passed else 0.0, tuple(errors)

    def promote(
        self,
        candidate: ExperienceSlice,
        evaluators: Sequence[Callable[[ExperienceSlice], float]],
        *,
        knowledge_versions: Mapping[str, str],
        expected_knowledge_versions: Mapping[str, str],
        minimum_quality: float = 1.0,
        reason: str = "offline candidate",
    ) -> TrainingVersion:
        if dict(knowledge_versions) != dict(expected_knowledge_versions):
            raise TrainingError("knowledge changed before training promotion")
        baseline = self.current(candidate.experience_id)
        baseline_passed, baseline_quality, baseline_errors = self._evaluate(baseline, evaluators)
        candidate_passed, candidate_quality, candidate_errors = self._evaluate(candidate, evaluators)
        if not candidate_passed:
            raise TrainingError("candidate failed evaluators: " + " | ".join(candidate_errors))
        if candidate_quality < minimum_quality:
            raise TrainingError("candidate below quality floor")
        if baseline_passed and candidate_quality < baseline_quality:
            raise TrainingError("candidate degrades replay quality")
        if not baseline_passed and not baseline_errors:
            raise TrainingError("invalid baseline state")
        versions = [version for identity, version in self._history if identity == candidate.experience_id]
        version = max(versions) + 1
        record = TrainingVersion(version, self._current[candidate.experience_id], candidate, reason)
        self._history[(candidate.experience_id, version)] = record
        self._current[candidate.experience_id] = version
        return record

    def rollback(
        self,
        experience_id: str,
        target_version: int,
        evaluators: Sequence[Callable[[ExperienceSlice], float]],
        *,
        knowledge_versions: Mapping[str, str],
        expected_knowledge_versions: Mapping[str, str],
    ) -> TrainingVersion:
        target = self._history[(experience_id, target_version)].experience
        return self.promote(
            target, evaluators, knowledge_versions=knowledge_versions,
            expected_knowledge_versions=expected_knowledge_versions,
            reason=f"revalidated rollback to {target_version}",
        )


@dataclass(frozen=True)
class ReplayTrace:
    trace_id: str
    payload: Mapping[str, Any]
    knowledge_versions: Mapping[str, str]
    expected_quality: float


class ReplayBuffer:
    def __init__(self) -> None:
        self._traces: list[ReplayTrace] = []

    def append(self, trace: ReplayTrace) -> None:
        if not trace.trace_id:
            raise TrainingError("replay trace needs identity")
        self._traces.append(copy.deepcopy(trace))

    def replay(
        self, evaluator: Callable[[Mapping[str, Any]], float], current_knowledge: Mapping[str, str]
    ) -> tuple[dict[str, Any], ...]:
        results = []
        for trace in self._traces:
            try:
                stale = {
                    key: (version, current_knowledge.get(key))
                    for key, version in trace.knowledge_versions.items()
                    if current_knowledge.get(key) != version
                }
                if stale:
                    raise TrainingError(f"stale replay knowledge: {stale}")
                quality = float(evaluator(trace.payload))
                results.append({
                    "trace_id": trace.trace_id, "quality": quality,
                    "passed": math.isfinite(quality) and quality >= trace.expected_quality,
                })
            except (ArithmeticError, TypeError, ValueError) as exc:
                results.append({"trace_id": trace.trace_id, "passed": False, "error": str(exc)})
        return tuple(results)
