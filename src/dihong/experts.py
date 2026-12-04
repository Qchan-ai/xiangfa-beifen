from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from .contracts import ExpertContext, ExpertContract, ExpertResult, KnowledgeRef, RecallContract
from .knowledge import KnowledgePool


class Expert(ABC):
    def __init__(self, contract: ExpertContract) -> None:
        self.contract = contract

    @abstractmethod
    def run(self, inputs: dict[str, Any], context: ExpertContext) -> ExpertResult:
        raise NotImplementedError


class FeatureValidatorExpert(Expert):
    def run(self, inputs: dict[str, Any], context: ExpertContext) -> ExpertResult:
        features = inputs.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("features must be a non-empty list")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in features):
            raise ValueError("features must contain only numbers")
        cleaned = [float(item) for item in features]
        if not all(math.isfinite(item) for item in cleaned):
            raise ValueError("features must be finite")
        return ExpertResult(
            expert_id=self.contract.expert_id,
            expert_version=self.contract.version,
            output_kind=self.contract.output_kind,
            value={"features": cleaned},
            evidence=[],
            knowledge_usage=[],
            depends_on=(),
            metrics={"feature_count": len(cleaned), "effective_depth": 1},
        )


class AffineClassifierExpert(Expert):
    """A toy numerical expert whose task weights live entirely in the shared pool."""

    def __init__(self, contract: ExpertContract, pool: KnowledgePool) -> None:
        super().__init__(contract)
        self.pool = pool

    def run(self, inputs: dict[str, Any], context: ExpertContext) -> ExpertResult:
        features = inputs.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("Affine classifier requires validated features")
        vector = [float(item) for item in features]
        if not self.contract.recall.refs:
            raise ValueError("Affine classifier has no knowledge reference")
        ref = self.contract.recall.refs[0]

        with self.pool.activate(ref, context.meeting_id, context.node_id, ablate=context.ablate) as lease:
            parameters = lease.parameters
            weights = parameters["weights"]
            bias = parameters["bias"]
            class_names = parameters["class_names"]
            if len(weights) != len(bias) or len(weights) != len(class_names):
                raise ValueError("Classifier knowledge shape is inconsistent")
            logits: list[float] = []
            for row, offset in zip(weights, bias):
                if len(row) != len(vector):
                    raise ValueError("Feature width does not match knowledge shape")
                logits.append(math.fsum(weight * value for weight, value in zip(row, vector)) + float(offset))
            peak = max(logits)
            exponentials = [math.exp(value - peak) for value in logits]
            denominator = math.fsum(exponentials)
            probabilities = [value / denominator for value in exponentials]
            best = max(range(len(logits)), key=lambda index: logits[index])
            ordered = sorted(logits, reverse=True)
            margin = ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]
            lease.mark_used()
            usage = lease.usage()

        value = {
            "logits": logits,
            "probabilities": probabilities,
            "label": class_names[best],
            "margin": margin,
        }
        evidence = [{
            "kind": "knowledge_parameter",
            "slice_id": ref.slice_id,
            "version": ref.version,
            "position": "classifier.affine",
            "parameter_count": usage["parameter_count"],
        }]
        return ExpertResult(
            expert_id=self.contract.expert_id,
            expert_version=self.contract.version,
            output_kind=self.contract.output_kind,
            value=value,
            evidence=evidence,
            knowledge_usage=[usage],
            depends_on=(),
            metrics={"feature_count": len(vector), "class_count": len(logits), "effective_depth": 1},
        )


class PredictionAuditExpert(Expert):
    def __init__(self, contract: ExpertContract, minimum_margin: float) -> None:
        super().__init__(contract)
        self.minimum_margin = float(minimum_margin)

    def run(self, inputs: dict[str, Any], context: ExpertContext) -> ExpertResult:
        prediction = inputs.get("prediction")
        if not isinstance(prediction, dict):
            return self._audit_result(False, 0, "prediction is not an object")
        logits = prediction.get("logits")
        margin = prediction.get("margin")
        label = prediction.get("label")
        if not isinstance(logits, list) or not logits or not isinstance(margin, (int, float)) or not label:
            return self._audit_result(False, 0, "prediction is missing logits, margin or label")
        finite = all(isinstance(item, (int, float)) and math.isfinite(float(item)) for item in logits)
        margin_ok = math.isfinite(float(margin)) and float(margin) >= self.minimum_margin
        checked_n = len(logits) + 1
        passed = finite and margin_ok
        detail = f"finite={finite}, margin={float(margin):.6g}, minimum_margin={self.minimum_margin:.6g}"
        return self._audit_result(passed, checked_n, detail, label=str(label))

    def _audit_result(self, passed: bool, checked_n: int, detail: str, label: str | None = None) -> ExpertResult:
        return ExpertResult(
            expert_id=self.contract.expert_id,
            expert_version=self.contract.version,
            output_kind=self.contract.output_kind,
            value={"passed": passed, "checked_n": checked_n, "detail": detail, "label": label},
            evidence=[{"kind": "domain_audit", "checked_n": checked_n}],
            knowledge_usage=[],
            depends_on=(),
            metrics={"effective_depth": 1},
        )


def build_bootstrap_experts(
    pool: KnowledgePool,
    knowledge_id: str,
    knowledge_version: str,
    minimum_margin: float,
) -> list[Expert]:
    validator_contract = ExpertContract(
        expert_id="feature_validator",
        capability="validate_numeric_features",
        version="1",
        input_kind="number[]",
        output_kind="conclusion",
        output_target="state.features",
    )
    classifier_contract = ExpertContract(
        expert_id="shared_affine_classifier",
        capability="classify_numeric_features",
        version="1",
        input_kind="number[]",
        output_kind="conclusion",
        output_target="state.prediction",
        recall=RecallContract(refs=(KnowledgeRef(knowledge_id, knowledge_version),)),
        position="classifier.affine",
    )
    audit_contract = ExpertContract(
        expert_id="prediction_auditor",
        capability="audit_prediction",
        version="1",
        input_kind="prediction",
        output_kind="conclusion",
        output_target="state.audit",
    )
    return [
        FeatureValidatorExpert(validator_contract),
        AffineClassifierExpert(classifier_contract, pool),
        PredictionAuditExpert(audit_contract, minimum_margin),
    ]
