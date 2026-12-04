"""Dihong native parameter-slice runtime, isolated from the historical MVP."""

from dihong.native.engine import ForwardResult, NativeMoeEngine
from dihong.native.library import BindingTable, KnowledgeLibrary
from dihong.native.specs import (
    EXPERT_PARAMETER_LIMIT,
    KNOWLEDGE_PARAMETER_LIMIT,
    ContractError,
    ExpertHierarchy,
    ExpertSlice,
    KnowledgeAddress,
    KnowledgeAdmission,
    KnowledgeEntry,
    ParameterBuffer,
)

__all__ = [
    "EXPERT_PARAMETER_LIMIT",
    "KNOWLEDGE_PARAMETER_LIMIT",
    "BindingTable",
    "ContractError",
    "ExpertHierarchy",
    "ExpertSlice",
    "ForwardResult",
    "KnowledgeAddress",
    "KnowledgeAdmission",
    "KnowledgeEntry",
    "KnowledgeLibrary",
    "NativeMoeEngine",
    "ParameterBuffer",
]
