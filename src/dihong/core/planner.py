"""Native parameterized planning and named agenda selection inside Dihong."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from dihong.core.composition import ExperienceSlice, KnowledgeEntry
from dihong.core.manual import ExecutionManual, ManualEvaluation, ManualError
from dihong.core.meeting import AgendaNode


class PlanningError(ValueError):
    pass


@dataclass(frozen=True)
class PlannerOutput:
    action: str
    probabilities: Mapping[str, float]
    features: Mapping[str, float]
    model_reference: str
    knowledge_references: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "probabilities": dict(self.probabilities),
            "features": dict(self.features),
            "model_reference": self.model_reference,
            "knowledge_references": list(self.knowledge_references),
        }


class NativePlannerModel:
    """A small softmax parameter model; no external model or hidden heuristic service."""

    DEFAULT_ACTIONS = ("keep", "remove_zero", "refresh_knowledge", "deepen", "add_validation")

    def __init__(
        self,
        experience: ExperienceSlice,
        *,
        feature_names: Sequence[str],
        actions: Sequence[str] = DEFAULT_ACTIONS,
        knowledge: Sequence[KnowledgeEntry] = (),
    ) -> None:
        self.experience = experience
        self.feature_names = tuple(feature_names)
        self.actions = tuple(actions)
        self.knowledge = tuple(knowledge)
        if not self.feature_names or not self.actions:
            raise PlanningError("planner features and actions must be non-empty")
        weights = tuple(float(value) for value in experience.parameters.get("weights", ()))
        bias = tuple(float(value) for value in experience.parameters.get("bias", ()))
        if len(weights) != len(self.actions) * len(self.feature_names) or len(bias) != len(self.actions):
            raise PlanningError("planner parameter shapes do not match features and actions")
        if any(not math.isfinite(value) for value in (*weights, *bias)):
            raise PlanningError("planner parameters must be finite")
        for entry in self.knowledge:
            if len(entry.parameter.values) != len(self.actions):
                raise PlanningError("planning knowledge must provide one value per action")

    @property
    def reference(self) -> str:
        return self.experience.reference

    @staticmethod
    def _hash_feature(text: str) -> float:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / float(2**64 - 1)

    def encode(
        self,
        task: Mapping[str, Any],
        manual: ExecutionManual | None,
        baseline: ManualEvaluation | None,
    ) -> dict[str, float]:
        nodes = manual.nodes if manual is not None else ()
        zero_nodes = 0
        for node in nodes:
            parameters = node.package.parameters
            if (
                node.package.contract.operator == "affine_delta"
                and not node.package.contract.knowledge_refs
                and all(float(value) == 0.0 for value in parameters.get("weights", ()))
                and all(float(value) == 0.0 for value in parameters.get("bias", ()))
            ):
                zero_nodes += 1
        text = str(task.get("text", task.get("task_id", "")))
        values = {
            "node_count": float(len(nodes)),
            "zero_fraction": zero_nodes / len(nodes) if nodes else 0.0,
            "zero_nodes": float(zero_nodes),
            "stale_knowledge": float(bool(task.get("knowledge_stale", False))),
            "baseline_quality": baseline.quality if baseline is not None else 0.0,
            "operator_cost": baseline.cost if baseline is not None and math.isfinite(baseline.cost) else 0.0,
            "risk": float(task.get("risk", 0.0)),
            "complexity": float(task.get("complexity", 0.0)),
            "streaming": float(bool(task.get("streaming", False))),
            "text_hash": self._hash_feature(text),
        }
        for key, value in task.get("features", {}).items():
            values[str(key)] = float(value)
        if any(not math.isfinite(value) for value in values.values()):
            raise PlanningError("task features must be finite")
        return {name: values[name] for name in self.feature_names}

    def forward_features(self, features: Mapping[str, float]) -> tuple[float, ...]:
        vector = tuple(float(features[name]) for name in self.feature_names)
        weights = self.experience.parameters["weights"]
        bias = self.experience.parameters["bias"]
        gates = self.experience.parameters.get("knowledge_gates", {})
        logits = []
        for action_index, _action in enumerate(self.actions):
            start = action_index * len(vector)
            logit = math.fsum(
                float(weights[start + index]) * vector[index] for index in range(len(vector))
            ) + float(bias[action_index])
            for entry in self.knowledge:
                gate = float(gates.get(entry.entry_id, 0.0))
                logit += gate * entry.parameter.values[action_index]
            logits.append(logit)
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        normalizer = math.fsum(exponentials)
        return tuple(value / normalizer for value in exponentials)

    def forward(
        self,
        task: Mapping[str, Any],
        manual: ExecutionManual | None = None,
        baseline: ManualEvaluation | None = None,
    ) -> PlannerOutput:
        features = self.encode(task, manual, baseline)
        probabilities = self.forward_features(features)
        selected = max(range(len(probabilities)), key=lambda index: (probabilities[index], -index))
        return PlannerOutput(
            self.actions[selected], dict(zip(self.actions, probabilities, strict=True)), features,
            self.reference, tuple(entry.reference for entry in self.knowledge),
        )

    @staticmethod
    def _rewrite_reference(value: Any, removed: str, replacement: str) -> Any:
        if isinstance(value, Mapping):
            output = {key: NativePlannerModel._rewrite_reference(item, removed, replacement) for key, item in value.items()}
            if output.get("$from") == removed:
                output["$from"] = replacement
            return output
        if isinstance(value, list):
            return [NativePlannerModel._rewrite_reference(item, removed, replacement) for item in value]
        if isinstance(value, tuple):
            return tuple(NativePlannerModel._rewrite_reference(item, removed, replacement) for item in value)
        return value

    def propose(
        self,
        manual: ExecutionManual,
        baseline: ManualEvaluation,
        *,
        task: Mapping[str, Any],
    ) -> ExecutionManual | None:
        decision = self.forward(task, manual, baseline)
        draft = copy.deepcopy(manual)
        action = decision.action
        if action == "keep":
            return None
        if action == "remove_zero":
            candidates = []
            for node in draft.nodes:
                contract = node.package.contract
                parameters = node.package.parameters
                if (
                    contract.operator == "affine_delta"
                    and not contract.knowledge_refs
                    and len(contract.depends_on) == 1
                    and node.node_id != draft.final_node
                    and all(float(value) == 0.0 for value in parameters.get("weights", ()))
                    and all(float(value) == 0.0 for value in parameters.get("bias", ()))
                ):
                    candidates.append(node.node_id)
            if not candidates:
                return None
            removed = candidates[0]
            replacement = next(node for node in draft.nodes if node.node_id == removed).package.contract.depends_on[0]
            remaining = [node for node in draft.nodes if node.node_id != removed]
            for node in remaining:
                node.inputs = self._rewrite_reference(node.inputs, removed, replacement)
                dependencies = tuple(dict.fromkeys(
                    replacement if dependency == removed else dependency
                    for dependency in node.package.contract.depends_on
                ))
                if dependencies != node.package.contract.depends_on:
                    node.package.contract = replace(
                        node.package.contract,
                        version=str(int(node.package.contract.version) + 1),
                        depends_on=dependencies,
                    )
                    node.depends_on = dependencies
            return replace(
                draft, nodes=tuple(remaining), created_by="dihong_native_planner",
                reason=f"parameterized action {action}; remove {removed}",
            )
        if action == "refresh_knowledge":
            available = task.get("available_knowledge", {})
            changed = False
            for node in draft.nodes:
                contract = node.package.contract
                refs = []
                for reference in contract.knowledge_refs:
                    replacement_ref = available.get(reference.knowledge_id, reference)
                    changed = changed or replacement_ref != reference
                    refs.append(replacement_ref)
                node.package.contract = replace(
                    contract, knowledge_refs=tuple(refs), version=str(int(contract.version) + 1)
                )
            if not changed:
                return None
            return replace(
                draft, created_by="dihong_native_planner",
                reason="parameterized refresh_knowledge action with explicit available refs",
            )
        if action == "deepen":
            target_id = str(task.get("depth_target", ""))
            target = next((node for node in draft.nodes if node.node_id == target_id), None)
            if target is None:
                return None
            target.package.contract = replace(
                target.package.contract, depth=target.package.contract.depth + 1,
                version=str(int(target.package.contract.version) + 1),
            )
            return replace(
                draft, created_by="dihong_native_planner",
                reason=f"parameterized depth increase for {target_id}",
            )
        if action == "add_validation":
            validation = task.get("validation_node")
            if not isinstance(validation, AgendaNode) or validation.node_id in {node.node_id for node in draft.nodes}:
                return None
            validation = copy.deepcopy(validation)
            validation.package.contract = replace(
                validation.package.contract, depends_on=(draft.final_node,)
            )
            validation.depends_on = (draft.final_node,)
            return replace(
                draft, nodes=(*draft.nodes, validation), final_node=validation.node_id,
                created_by="dihong_native_planner", reason="parameterized validation-node action",
            )
        raise PlanningError(f"unsupported planner action: {action}")

    def build_manual(self, task: Mapping[str, Any]) -> ExecutionManual:
        """Compose a fresh DAG from native candidate scores when no agenda card matches."""

        candidates = tuple(task.get("candidate_nodes", ()))
        if not candidates or any(not isinstance(node, AgendaNode) for node in candidates):
            raise PlanningError("fresh planning requires registered candidate nodes")
        final_node = str(task.get("final_node", candidates[-1].node_id))
        by_id = {node.node_id: node for node in candidates}
        if final_node not in by_id:
            raise PlanningError("fresh planning final node is unavailable")
        threshold = float(task.get("selection_threshold", 0.0))
        selected: dict[str, AgendaNode] = {}

        def include(node_id: str) -> None:
            node = by_id[node_id]
            for dependency in node.package.contract.depends_on:
                if dependency not in by_id:
                    raise PlanningError(f"missing candidate dependency: {dependency}")
                include(dependency)
            feature = self._hash_feature(str(task.get("text", "")) + "|" + node_id)
            score = self.forward_features({name: feature for name in self.feature_names})[0]
            if node_id == final_node or score >= threshold:
                selected[node_id] = copy.deepcopy(node)

        include(final_node)
        ordered = [selected[node.node_id] for node in candidates if node.node_id in selected]
        return ExecutionManual(
            str(task.get("manual_id", "fresh-manual")), 1, 0, tuple(ordered), final_node,
            "dihong_native_planner", "fresh dependency plan from native candidate scores",
        )


@dataclass(frozen=True)
class AgendaCard:
    card_id: str
    names: tuple[str, ...]
    gives: tuple[str, ...]
    manual: ExecutionManual
    status: str = "active"


class AgendaCardLibrary:
    def __init__(self) -> None:
        self._cards: dict[str, AgendaCard] = {}

    def register(self, card: AgendaCard) -> None:
        if card.card_id in self._cards:
            raise PlanningError("duplicate agenda card")
        self._cards[card.card_id] = card

    def match(self, names: Sequence[str], needs: Sequence[str]) -> AgendaCard | None:
        named = set(names)
        required = set(needs)
        for card in self._cards.values():
            if card.status == "active" and named.intersection(card.names) and required.issubset(card.gives):
                return card
        return None


class NameGate:
    """Only named candidate pools are read or scored."""

    def __init__(self) -> None:
        self._packages: dict[str, tuple[AgendaNode, ...]] = {}
        self.reads: list[str] = []

    def register(self, name: str, packages: Sequence[AgendaNode]) -> None:
        if not name or not packages:
            raise PlanningError("named gates require candidates")
        self._packages[name] = tuple(packages)

    def select(self, name: str, planner: NativePlannerModel, task: Mapping[str, Any]) -> tuple[AgendaNode, ...]:
        if name not in self._packages:
            raise PlanningError(f"unnamed or unknown direction: {name}")
        self.reads.append(name)
        candidates = self._packages[name]
        threshold = float(task.get("selection_threshold", 0.0))
        selected = []
        for node in candidates:
            feature = planner._hash_feature(str(task.get("text", "")) + "|" + node.node_id)
            score = planner.forward_features({feature_name: feature for feature_name in planner.feature_names})[0]
            if score >= threshold:
                selected.append(copy.deepcopy(node))
        if not selected:
            raise PlanningError("name gate selected no package")
        return tuple(selected)


class NativeHost:
    def __init__(self, planner: NativePlannerModel, cards: AgendaCardLibrary) -> None:
        self.planner = planner
        self.cards = cards

    def plan(self, task: Mapping[str, Any]) -> ExecutionManual:
        card = self.cards.match(task.get("names", ()), task.get("needs", ()))
        if card is not None:
            return copy.deepcopy(card.manual)
        return self.planner.build_manual(task)
