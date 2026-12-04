"""Seven-level knowledge graph and external many-to-many bindings."""

from __future__ import annotations

from dihong.native.specs import (
    ContractError,
    KnowledgeAddress,
    KnowledgeAdmission,
    KnowledgeEntry,
)


class KnowledgeLibrary:
    """Pure knowledge nodes; admissions and runtime statistics stay outside entries."""

    def __init__(self) -> None:
        self._parents: dict[KnowledgeAddress, str] = {}
        self._entries: dict[KnowledgeAddress, KnowledgeEntry] = {}

    def define_parent(self, address: KnowledgeAddress, what: str) -> None:
        if address.is_leaf:
            raise ContractError("a seven-level address is a leaf entry, not a parent definition")
        if not isinstance(what, str) or not what.strip():
            raise ContractError("parent nodes must also state what they mean")
        if address in self._parents:
            raise ContractError(f"parent already exists: {address.key}")
        self._parents[address] = what

    def _validate_admission(
        self, entry: KnowledgeEntry, admission: KnowledgeAdmission
    ) -> None:
        if not admission.accepted:
            raise ContractError("knowledge must pass all four semantic admission checks")
        missing = [address.key for address in entry.address.ancestors() if address not in self._parents]
        if missing:
            raise ContractError(f"missing semantic parents: {missing}")

    def add(self, entry: KnowledgeEntry, admission: KnowledgeAdmission) -> None:
        if entry.address in self._entries:
            raise ContractError(f"knowledge path already exists: {entry.address.key}")
        self._validate_admission(entry, admission)
        self._entries[entry.address] = entry

    def replace(self, entry: KnowledgeEntry, admission: KnowledgeAdmission) -> None:
        if entry.address not in self._entries:
            raise ContractError(f"cannot replace unknown knowledge: {entry.address.key}")
        self._validate_admission(entry, admission)
        self._entries[entry.address] = entry

    def entry(self, address: KnowledgeAddress) -> KnowledgeEntry:
        try:
            return self._entries[address]
        except KeyError as exc:
            raise ContractError(f"unknown knowledge entry: {address.key}") from exc

    def resolve(self, prefix: KnowledgeAddress) -> tuple[KnowledgeEntry, ...]:
        return tuple(
            self._entries[address]
            for address in sorted(self._entries)
            if prefix.is_prefix_of(address)
        )

    def graph(self) -> dict[str, str]:
        """Full address + 'what' map, without parameter payloads or runtime state."""

        graph = {address.key: what for address, what in self._parents.items()}
        graph.update({address.key: entry.what for address, entry in self._entries.items()})
        return {key: graph[key] for key in sorted(graph)}


class BindingTable:
    """Expert -> one or more knowledge subtrees/entries; no ownership semantics."""

    def __init__(self) -> None:
        self._bindings: dict[str, list[KnowledgeAddress]] = {}

    def bind(self, expert_name: str, address: KnowledgeAddress) -> None:
        bindings = self._bindings.setdefault(expert_name, [])
        if address not in bindings:
            bindings.append(address)

    def bindings_for(self, expert_name: str) -> tuple[KnowledgeAddress, ...]:
        return tuple(self._bindings.get(expert_name, ()))

    def resolve(
        self, expert_name: str, library: KnowledgeLibrary
    ) -> tuple[KnowledgeEntry, ...]:
        resolved: dict[KnowledgeAddress, KnowledgeEntry] = {}
        for prefix in self.bindings_for(expert_name):
            matches = library.resolve(prefix)
            if not matches:
                raise ContractError(
                    f"binding for {expert_name} points to missing knowledge: {prefix.key}"
                )
            for entry in matches:
                resolved[entry.address] = entry
        return tuple(resolved[address] for address in sorted(resolved))
