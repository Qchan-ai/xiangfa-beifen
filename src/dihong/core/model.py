"""Dihong native composition root: its own parameters, planner, knowledge pool and meetings."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from dihong.core.capabilities import CapabilityLayer, ExperienceCapabilityCatalog, default_capability_layers
from dihong.core.composition import (
    CompositeExpert,
    CompositeResult,
    ExperienceSlice,
    ExpertFactory,
    KnowledgeLibrary,
)
from dihong.core.contracts import (
    KnowledgeActivation,
    KnowledgeApplicabilityError,
    KnowledgeRef,
    KnowledgeVersionError,
)
from dihong.core.general_operators import NativeOperatorExecutor
from dihong.core.manual import (
    ExecutionManual,
    ManualGovernor,
    ManualRegistry,
    ManualValidator,
    PromotionPolicy,
    ValidationCase,
)
from dihong.core.meeting import DynamicMeeting
from dihong.core.parameters import (
    ParameterBudget,
    ParameterGraph,
    SharedParameterPool,
    TensorRef,
)
from dihong.core.planner import AgendaCardLibrary, NativeHost, NativePlannerModel
from dihong.core.pool import AdaptiveKnowledgePool, PoolLease
from dihong.core.resources import ResourceLedger
from dihong.core.runtime import MeetingRuntime, MeetingSession


class LibraryKnowledgeCatalog:
    """Meeting activation adapter over the one canonical KnowledgeLibrary."""

    def __init__(self, library: KnowledgeLibrary) -> None:
        self.library = library

    def activate(self, ref: KnowledgeRef, input_state: Mapping[str, Any], step: int) -> KnowledgeActivation:
        entry = self.library.get(ref.knowledge_id, ref.version)
        if input_state.get("domain") not in entry.domains or input_state.get("domain") != ref.applicable_to:
            raise KnowledgeApplicabilityError("knowledge is not applicable to this meeting domain")
        if entry.parameter.version != ref.version or entry.status != "active":
            raise KnowledgeVersionError("knowledge version requires recheck")
        return KnowledgeActivation(ref, entry.parameter.values, step)

    def version_vector(self) -> dict[str, str]:
        return self.library.version_vector()


class DihongModel:
    """A native lightweight model body; no external model is constructed or called."""

    def __init__(
        self,
        knowledge: KnowledgeLibrary | None = None,
        planner: NativePlannerModel | None = None,
        *,
        cards: AgendaCardLibrary | None = None,
        registry: ManualRegistry | None = None,
        pool_capacity_parameters: int = 1_000_000,
        ledger: ResourceLedger | None = None,
        parameter_budget_bytes: int | None = None,
        experience_graph: ParameterGraph | None = None,
        knowledge_graph: ParameterGraph | None = None,
        dynamic_operators: Mapping[str, Callable[..., Mapping[str, Any]]] | None = None,
    ) -> None:
        self.knowledge = knowledge or KnowledgeLibrary()
        self.planner = planner
        self.cards = cards or AgendaCardLibrary()
        self.host = NativeHost(planner, self.cards) if planner is not None else None
        self.factory = ExpertFactory(self.knowledge)
        self.pool = AdaptiveKnowledgePool(self.knowledge, capacity_parameters=pool_capacity_parameters)
        self.catalog = LibraryKnowledgeCatalog(self.knowledge)
        self.executor = NativeOperatorExecutor()
        self.capabilities = ExperienceCapabilityCatalog(self.executor.available_operators())
        for layer in default_capability_layers():
            self.capabilities.register(layer)
        self.registry = registry or ManualRegistry()
        self.runtime = MeetingRuntime(self.catalog, executor=self.executor)
        self.ledger = ledger or ResourceLedger()
        self.validator = ManualValidator(self.catalog, executor=self.executor)
        self.governor = ManualGovernor(self.registry, self.validator, PromotionPolicy(minimum_quality=1.0))
        self._leases: dict[str, list[PoolLease]] = {}
        self.experience_graph = experience_graph or ParameterGraph("experience")
        self.knowledge_graph = knowledge_graph or ParameterGraph("knowledge")
        if self.experience_graph.kind != "experience" or self.knowledge_graph.kind != "knowledge":
            raise ValueError("dynamic parameter graph kinds differ")
        self.shared_pool = (
            SharedParameterPool(ParameterBudget(parameter_budget_bytes))
            if parameter_budget_bytes is not None else None
        )
        self.dynamic_operators = dict(dynamic_operators or {})

    def register_parameter(self, ref: TensorRef, loader: Callable[[], Any]) -> TensorRef:
        """Register only an address and lazy loader in the matching hot graph."""

        graph = self.experience_graph if ref.kind == "experience" else self.knowledge_graph
        return graph.register(ref, loader)

    def open_meeting(
        self,
        meeting_id: str,
        raw_input: Any,
        *,
        budget_bytes: int | None = None,
        operators: Mapping[str, Callable[..., Mapping[str, Any]]] | None = None,
    ) -> DynamicMeeting:
        """Open the native meeting directly; no planner or pre-generated manual runs."""

        if self.shared_pool is None:
            if budget_bytes is None:
                raise ValueError("the first dynamic meeting requires an explicit parameter byte budget")
            self.shared_pool = SharedParameterPool(ParameterBudget(budget_bytes))
        elif budget_bytes is not None and budget_bytes != self.shared_pool.budget.total_bytes:
            raise ValueError("a model-wide shared pool cannot change its budget between meetings")
        dynamic_operators = dict(self.dynamic_operators)
        dynamic_operators.update(operators or {})
        return DynamicMeeting(
            meeting_id,
            raw_input,
            experience_graph=self.experience_graph,
            knowledge_graph=self.knowledge_graph,
            pool=self.shared_pool,
            operators=dynamic_operators,
        )

    def register_experience(self, experience: ExperienceSlice) -> None:
        self.factory.register_experience(experience)

    def register_capability(self, layer: CapabilityLayer, *, supersedes: str = "") -> CapabilityLayer:
        return self.capabilities.register(layer, supersedes=supersedes)

    def capability_status(self, capability_id: str, *, real_task_validated: bool = False) -> dict[str, Any]:
        return self.capabilities.assess(capability_id, real_task_validated=real_task_validated)

    def run_primitive(self, name: str, inputs: Any, parameters: Mapping[str, Any]) -> Any:
        """Execute a native small-shape primitive, never an external source model."""

        with self.ledger.measure(f"primitive:{name}", logical_operator_calls=1):
            return self.executor.execute_primitive(name, inputs, parameters)

    def compose(self, experience: ExperienceSlice, knowledge_ids: Sequence[str]) -> CompositeExpert:
        return self.factory.compose(experience, list(knowledge_ids))

    def plan(self, task: Mapping[str, Any]) -> ExecutionManual:
        if self.host is None:
            raise ValueError("legacy planning is not configured; use open_meeting for the native direct path")
        return self.host.plan(task)

    def plan_and_register(self, task: Mapping[str, Any]) -> ExecutionManual:
        manual = self.plan(task)
        return self.registry.register_initial(manual)

    def start_meeting(
        self,
        meeting_id: str,
        manual: ExecutionManual,
        *,
        task_inputs: Mapping[str, Any],
        expectations: Mapping[str, Mapping[str, Any]],
        input_chunks: Sequence[Any] = (),
        now: int = 0,
    ) -> MeetingSession:
        if meeting_id in self._leases:
            raise ValueError("duplicate model meeting identity")
        leases = []
        for node in manual.nodes:
            for ref in node.package.contract.knowledge_refs:
                leases.append(self.pool.acquire(
                    ref.knowledge_id, meeting_id=meeting_id,
                    experience_id=node.package.contract.package_id, now=now,
                ))
        self._leases[meeting_id] = leases
        return self.runtime.start(
            meeting_id, manual, task_inputs=task_inputs,
            expectations=expectations, input_chunks=input_chunks,
        )

    def run_meeting(self, session: MeetingSession) -> MeetingSession:
        with self.ledger.measure(
            f"meeting:{session.meeting_id}",
            logical_operator_calls=len(session.pending),
            knowledge_unique_parameters=self.pool.resident_parameters,
        ):
            self.runtime.run_ready(session)
        return session

    def forward_expert(
        self,
        experience: ExperienceSlice,
        knowledge_ids: Sequence[str],
        vector: Sequence[float],
        *,
        domain: str,
        meeting_id: str,
        now: int = 0,
    ) -> CompositeResult:
        leases = [
            self.pool.acquire(
                entry_id, meeting_id=meeting_id, experience_id=experience.experience_id, now=now,
            )
            for entry_id in knowledge_ids
        ]
        self._leases.setdefault(meeting_id, []).extend(leases)
        expert = CompositeExpert(experience, tuple(lease.knowledge for lease in leases))
        with self.ledger.measure(
            f"expert:{experience.experience_id}", logical_operator_calls=1,
            expert_parameters=experience.parameter_count,
            knowledge_referenced_parameters=expert.referenced_knowledge_parameters,
            knowledge_unique_parameters=expert.unique_resident_parameters,
        ):
            return expert.forward(vector, domain=domain)

    def improve(
        self,
        manual_id: str,
        cases: Sequence[ValidationCase],
        *,
        task: Mapping[str, Any],
    ):
        if self.planner is None:
            raise ValueError("legacy improvement requires an explicitly configured legacy planner")
        return self.governor.improve(
            manual_id, cases,
            lambda manual, baseline: self.planner.propose(manual, baseline, task=task),
        )

    def end_meeting(self, meeting_id: str) -> None:
        self.pool.end_meeting(meeting_id)
        self._leases.pop(meeting_id, None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "model": "dihong-native-lightweight",
            "external_model": False,
            "knowledge_versions": self.knowledge.version_vector(),
            "planner": self.planner.reference if self.planner is not None else None,
            "pool": self.pool.snapshot(),
            "capabilities": self.capabilities.snapshot(),
            "active_meetings": sorted(self._leases),
            "experience_graph": self.experience_graph.snapshot(),
            "knowledge_graph": self.knowledge_graph.snapshot(),
            "shared_pool": self.shared_pool.snapshot() if self.shared_pool is not None else None,
        }
