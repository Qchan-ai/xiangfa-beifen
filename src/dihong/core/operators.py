"""Shared operators for neural deltas and structured conclusions."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from dihong.core.contracts import (
    ContractError,
    KnowledgeActivation,
    Package,
    PackageResult,
)


class PackageExecutor:
    """One generic dispatcher; packages carry data, not per-expert run methods."""

    def execute(
        self,
        package: Package,
        inputs: Mapping[str, Any],
        activations: Sequence[KnowledgeActivation],
        router_weight: float = 1.0,
    ) -> PackageResult:
        contract = package.contract
        if (
            contract.dispatch != "call"
            or contract.time != "event"
            or contract.async_mode != "sync"
            or contract.capacity != "buffer"
            or contract.rng != "deterministic"
            or contract.replay is not True
            or contract.cascade_invalidate != "needs_recheck"
            or contract.fail != "reject"
            or contract.valid_when
        ):
            raise ContractError("package declares an execution mode not implemented by this core")
        if contract.depth != 1:
            raise ContractError("current built-in operators only implement depth=1; deeper execution is unverified")
        if contract.operator == "affine_delta":
            return self._affine_delta(package, inputs, activations, router_weight)
        if contract.operator == "threshold_conclusion":
            return self._threshold_conclusion(package, inputs, activations)
        raise ContractError(f"unknown shared operator: {contract.operator}")

    @staticmethod
    def _affine_delta(
        package: Package,
        inputs: Mapping[str, Any],
        activations: Sequence[KnowledgeActivation],
        router_weight: float,
    ) -> PackageResult:
        contract = package.contract
        if contract.output_kind != "delta" or contract.combine != "weighted_residual":
            raise ContractError("affine_delta requires a weighted-residual delta contract")
        vector = tuple(float(value) for value in inputs["vector"])
        weights = tuple(float(value) for value in package.parameters["weights"])
        bias = tuple(float(value) for value in package.parameters["bias"])
        size = len(vector)
        if size == 0 or len(weights) != size * size or len(bias) != size:
            raise ContractError("affine parameters and input dimensions do not match")
        if any(not math.isfinite(value) for value in (*vector, *weights, *bias, router_weight)):
            raise ContractError("affine inputs, parameters, and router weight must be finite")
        delta = [
            math.fsum(weights[row * size + column] * vector[column] for column in range(size))
            + bias[row]
            for row in range(size)
        ]
        for activation in activations:
            if len(activation.parameters) != size:
                raise ContractError("knowledge activation dimension does not match affine delta")
            for index, value in enumerate(activation.parameters):
                delta[index] += value
        state = tuple(vector[index] + router_weight * delta[index] for index in range(size))
        evidence = tuple(activation.evidence for activation in activations)
        return PackageResult(
            package_id=contract.package_id,
            package_version=contract.version,
            output_kind="delta",
            value=tuple(delta),
            state=state,
            evidence=evidence,
            knowledge_usage=tuple(activations),
            metrics={
                "depth": 1,
                "operator": contract.operator,
                "combine": contract.combine,
                "position": contract.position,
                "weight_by": contract.weight_by,
                "router_weight": router_weight,
            },
        )

    @staticmethod
    def _threshold_conclusion(
        package: Package,
        inputs: Mapping[str, Any],
        activations: Sequence[KnowledgeActivation],
    ) -> PackageResult:
        contract = package.contract
        if contract.output_kind != "conclusion":
            raise ContractError("threshold_conclusion requires a structured conclusion contract")
        score = float(inputs["score"])
        threshold = float(package.parameters["threshold"])
        if not math.isfinite(score) or not math.isfinite(threshold):
            raise ContractError("threshold score and parameter must be finite")
        evidence = tuple(activation.evidence for activation in activations)
        return PackageResult(
            package_id=contract.package_id,
            package_version=contract.version,
            output_kind="conclusion",
            value={"label": "high" if score >= threshold else "low", "score": score},
            state=None,
            evidence=evidence,
            knowledge_usage=tuple(activations),
            metrics={"depth": 1, "operator": contract.operator, "combine": contract.combine},
        )
