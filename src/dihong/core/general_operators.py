"""General native execution modes used by resumable Dihong meetings."""

from __future__ import annotations

import math
import random
import re
from dataclasses import replace
from typing import Any, Mapping, Sequence

from dihong.core.contracts import ContractError, KnowledgeActivation, Package, PackageResult
from dihong.core.model_primitives import PRIMITIVES


_VALID = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)(==|!=|>=|<=|>|<)(.+)$")


def _lookup(inputs: Mapping[str, Any], path: str) -> Any:
    current: Any = inputs
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ContractError(f"valid_when input is missing: {path}")
        current = current[part]
    return current


def check_valid_when(expressions: Sequence[str], inputs: Mapping[str, Any]) -> None:
    for expression in expressions:
        match = _VALID.fullmatch(expression)
        if not match:
            raise ContractError("valid_when supports only path comparison expressions")
        path, operator, literal = match.groups()
        actual = _lookup(inputs, path)
        expected: Any = literal
        if literal in {"true", "false"}:
            expected = literal == "true"
        else:
            try:
                expected = float(literal)
            except ValueError:
                expected = literal
        try:
            passed = {
                "==": actual == expected, "!=": actual != expected,
                ">=": actual >= expected, "<=": actual <= expected,
                ">": actual > expected, "<": actual < expected,
            }[operator]
        except TypeError as exc:
            raise ContractError(f"valid_when comparison type mismatch: {expression}") from exc
        if not passed:
            raise ContractError(f"valid_when rejected execution: {expression}")


class NativeOperatorExecutor:
    """Data-driven native operators; modes are explicit and unsupported combinations fail."""

    @staticmethod
    def available_operators() -> frozenset[str]:
        return frozenset(PRIMITIVES) | {"affine_delta", "affine_shared_v1", "threshold_conclusion", "external_action"}

    @staticmethod
    def execute_primitive(name: str, inputs: Any, parameters: Mapping[str, Any]) -> Any:
        try:
            primitive = PRIMITIVES[name]
        except KeyError as error:
            raise ContractError(f"unknown model primitive: {name}") from error
        return primitive(inputs, parameters)

    def execute(
        self,
        package: Package,
        inputs: Mapping[str, Any],
        activations: Sequence[KnowledgeActivation],
        router_weight: float = 1.0,
    ) -> PackageResult:
        contract = package.contract
        check_valid_when(contract.valid_when, inputs)
        if contract.capacity == "reject" and int(inputs.get("_capacity_remaining", 0)) <= 0:
            raise ContractError("capacity admission rejected before computation")
        if contract.capacity not in {"buffer", "dropless", "reject"}:
            raise ContractError("unknown capacity policy")
        if contract.dispatch == "token":
            vectors = inputs.get("vector")
            if not isinstance(vectors, Sequence) or not vectors or not isinstance(vectors[0], Sequence):
                raise ContractError("token dispatch requires a sequence of vectors")
            results = []
            for token_index, vector in enumerate(vectors):
                token_inputs = dict(inputs)
                token_inputs["vector"] = vector
                token_inputs["stream_index"] = token_index
                token_contract = replace(contract, dispatch="sample")
                results.append(self.execute(Package(token_contract, package.parameters), token_inputs, activations, router_weight))
            return PackageResult(
                contract.package_id, contract.version, "delta",
                tuple(result.value for result in results), tuple(result.state for result in results),
                tuple(dict.fromkeys(item for result in results for item in result.evidence)),
                tuple(activations), {"depth": contract.depth, "dispatch": "token", "tokens": len(results)},
            )
        if contract.dispatch not in {"call", "sample"}:
            raise ContractError("dispatch must be call, sample or token")
        if contract.time == "step" and "step" not in inputs:
            raise ContractError("step-timed package requires inputs.step")
        if contract.time == "rollout" and "rollout_step" not in inputs:
            raise ContractError("rollout package requires inputs.rollout_step")
        if contract.time == "stream" and "stream_index" not in inputs:
            raise ContractError("stream package requires inputs.stream_index")
        if contract.time not in {"event", "step", "rollout", "stream"}:
            raise ContractError("unknown time mode")
        if contract.async_mode != "sync":
            raise ContractError("async packages must be scheduled through MeetingRuntime")
        if contract.operator == "threshold_conclusion":
            if contract.depth != 1:
                raise ContractError("threshold conclusion has depth=1 semantics")
            result = PackageExecutorThreshold.execute(package, inputs, activations)
            result.metrics.update(self._mode_metrics(contract, inputs, router_weight))
            return result
        if contract.operator == "external_action":
            if contract.output_kind != "action" or "action" not in inputs:
                raise ContractError("external_action needs an action output and input payload")
            return PackageResult(
                contract.package_id, contract.version, "action", inputs["action"], None,
                tuple(item.evidence for item in activations), tuple(activations),
                {"depth": 1, "operator": "external_action", "async_mode": "waiting_external"},
            )
        if contract.operator in PRIMITIVES:
            if activations:
                raise ContractError("model primitives reject knowledge activation until an explicit composition rule is declared")
            value = self.execute_primitive(contract.operator, inputs.get("value"), package.parameters)
            metrics = self._mode_metrics(contract, inputs, router_weight)
            metrics["operator"] = contract.operator
            metrics["execution_scope"] = "small_shape_primitive"
            return PackageResult(
                contract.package_id, contract.version, contract.output_kind, value, value,
                (), (), metrics,
            )
        if contract.operator not in {"affine_delta", "affine_shared_v1"} or contract.output_kind != "delta":
            raise ContractError("unknown native operator or output semantics")
        return self._affine(package, inputs, activations, router_weight)

    @staticmethod
    def _mode_metrics(contract, inputs, router_weight) -> dict[str, Any]:
        metrics = {
            "depth": contract.depth, "dispatch": contract.dispatch, "time": contract.time,
            "async": contract.async_mode, "capacity": contract.capacity, "rng": contract.rng,
            "replay": contract.replay, "position": contract.position, "weight_by": contract.weight_by,
            "combine": contract.combine, "output_target": contract.output_target,
            "router_weight": router_weight,
        }
        for key in ("step", "rollout_step", "stream_index"):
            if key in inputs:
                metrics[key] = inputs[key]
        return metrics

    def _affine(
        self,
        package: Package,
        inputs: Mapping[str, Any],
        activations: Sequence[KnowledgeActivation],
        router_weight: float,
    ) -> PackageResult:
        contract = package.contract
        vector = tuple(float(value) for value in inputs["vector"])
        weights = tuple(float(value) for value in package.parameters["weights"])
        bias = tuple(float(value) for value in package.parameters["bias"])
        size = len(vector)
        if size == 0 or len(weights) != size * size or len(bias) != size:
            raise ContractError("affine parameters and input dimensions differ")
        if any(not math.isfinite(value) for value in (*vector, *weights, *bias, router_weight)):
            raise ContractError("affine values must be finite")
        if contract.combine not in {"weighted_residual", "replace", "append", "candidate_only"}:
            raise ContractError("unsupported neural combine mode")
        if contract.combine == "append" and contract.depth != 1:
            raise ContractError("append changes hidden size and therefore requires depth=1")
        if contract.position not in {"hidden.residual", "input", "output"}:
            raise ContractError("unsupported merge position")
        if contract.weight_by not in {"router", "router.demo", "constant"}:
            raise ContractError("unsupported weight source")
        effective_weight = 1.0 if contract.weight_by == "constant" else router_weight
        seed = None
        if contract.rng == "seeded":
            if "_seed" not in inputs:
                raise ContractError("seeded execution requires inputs._seed")
            seed = int(inputs["_seed"])
            effective_weight *= random.Random(seed).uniform(0.5, 1.5)
        elif contract.rng != "deterministic":
            raise ContractError("rng must be deterministic or seeded")
        current = vector
        final_delta = tuple(0.0 for _ in vector)
        for _depth_index in range(contract.depth):
            delta = [
                math.fsum(weights[row * size + column] * current[column] for column in range(size))
                + bias[row]
                for row in range(size)
            ]
            for activation in activations:
                if len(activation.parameters) != size:
                    raise ContractError("knowledge activation dimension differs")
                gate = 1.0
                if contract.operator == "affine_shared_v1":
                    gate = float(package.parameters.get("knowledge_gates", {}).get(
                        activation.ref.knowledge_id, 0.0
                    ))
                    if not math.isfinite(gate):
                        raise ContractError("composite knowledge gate must be finite")
                for index, value in enumerate(activation.parameters):
                    delta[index] += gate * value
            final_delta = tuple(delta)
            base = vector if contract.position == "input" else current
            if contract.combine == "weighted_residual":
                current = tuple(base[index] + effective_weight * delta[index] for index in range(size))
            elif contract.combine == "replace":
                current = tuple(delta)
            elif contract.combine == "append":
                current = tuple(base) + tuple(delta)
            elif contract.combine == "candidate_only":
                current = base
        evidence = tuple(activation.evidence for activation in activations)
        metrics = self._mode_metrics(contract, inputs, effective_weight)
        metrics["operator"] = contract.operator
        if seed is not None and contract.replay:
            metrics["seed"] = seed
        return PackageResult(
            contract.package_id, contract.version, "delta", final_delta, current,
            evidence, tuple(activations), metrics,
        )


class PackageExecutorThreshold:
    @staticmethod
    def execute(
        package: Package, inputs: Mapping[str, Any], activations: Sequence[KnowledgeActivation]
    ) -> PackageResult:
        if package.contract.output_kind != "conclusion":
            raise ContractError("threshold requires conclusion output")
        score = float(inputs["score"])
        threshold = float(package.parameters["threshold"])
        if not math.isfinite(score) or not math.isfinite(threshold):
            raise ContractError("threshold values must be finite")
        return PackageResult(
            package.contract.package_id, package.contract.version, "conclusion",
            {"label": "high" if score >= threshold else "low", "score": score}, None,
            tuple(item.evidence for item in activations), tuple(activations),
            {"depth": 1, "operator": "threshold_conclusion"},
        )
