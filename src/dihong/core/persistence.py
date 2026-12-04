"""Atomic JSON persistence and cross-process serialization for execution manuals."""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from dihong.core.contracts import KnowledgeRef, Package, PackageContract
from dihong.core.manual import ExecutionManual, ManualError, ManualRegistry
from dihong.core.meeting import AgendaNode


class RegistryPersistenceError(ManualError):
    pass


def _manual_from_dict(document: dict[str, Any]) -> ExecutionManual:
    nodes = []
    for item in document["nodes"]:
        package = item["package"]
        contract_data = dict(package["contract"])
        contract_data["knowledge_refs"] = tuple(
            KnowledgeRef(**ref) for ref in contract_data.get("knowledge_refs", ())
        )
        for key in ("depends_on", "quality_gates", "valid_when", "online_mutable"):
            contract_data[key] = tuple(contract_data.get(key, ()))
        nodes.append(AgendaNode(
            item["node_id"],
            Package(PackageContract(**contract_data), copy.deepcopy(package["parameters"])),
            copy.deepcopy(item["inputs"]), copy.deepcopy(item.get("expected")),
            tuple(item.get("depends_on", ())), float(item.get("router_weight", 1.0)),
        ))
    return ExecutionManual(
        document["manual_id"], int(document["version"]), int(document["parent_version"]),
        tuple(nodes), document["final_node"], document["created_by"], document["reason"],
    )


@contextmanager
def _process_lock(path: Path, timeout_seconds: float = 5.0) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            deadline = time.monotonic() + timeout_seconds
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RegistryPersistenceError("timed out waiting for registry lock")
                    time.sleep(0.01)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


class PersistentManualRegistry:
    """Every operation reloads under an OS lock; mutations use atomic replace."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._thread_lock = threading.RLock()

    def _load_unlocked(self) -> ManualRegistry:
        registry = ManualRegistry()
        if not self.path.exists():
            return registry
        document = json.loads(self.path.read_text(encoding="utf-8"))
        if document.get("schema") != "dihong.manual-registry.v1":
            raise RegistryPersistenceError("unknown registry schema")
        for item in document.get("manuals", ()):
            manual = _manual_from_dict(item)
            if item.get("signature") != manual.signature:
                raise RegistryPersistenceError("registry content signature mismatch")
            registry._manuals[(manual.manual_id, manual.version)] = manual
        registry._states = {
            (str(item["manual_id"]), int(item["version"])): str(item["state"])
            for item in document.get("states", ())
        }
        registry._current = {
            str(item["manual_id"]): int(item["version"]) for item in document.get("current", ())
        }
        if set(registry._states) != set(registry._manuals):
            raise RegistryPersistenceError("registry states and manuals differ")
        if any((key, version) not in registry._manuals for key, version in registry._current.items()):
            raise RegistryPersistenceError("registry current pointer is missing")
        return registry

    def _save_unlocked(self, registry: ManualRegistry) -> None:
        document = {
            "schema": "dihong.manual-registry.v1",
            "manuals": [manual.to_dict() for _key, manual in sorted(registry._manuals.items())],
            "states": [
                {"manual_id": key, "version": version, "state": state}
                for (key, version), state in sorted(registry._states.items())
            ],
            "current": [
                {"manual_id": key, "version": version} for key, version in sorted(registry._current.items())
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + f".{os.getpid()}.tmp")
        serialized = json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        temporary.write_text(serialized, encoding="utf-8")
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
        readback = json.loads(self.path.read_text(encoding="utf-8"))
        if readback != json.loads(serialized):
            raise RegistryPersistenceError("registry readback mismatch")

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[ManualRegistry]:
        with self._thread_lock:
            with _process_lock(self.path.with_suffix(self.path.suffix + ".lock")):
                registry = self._load_unlocked()
                yield registry
                if write:
                    self._save_unlocked(registry)

    def register_initial(self, manual: ExecutionManual) -> ExecutionManual:
        with self._transaction(write=True) as registry:
            return registry.register_initial(manual)

    def get(self, manual_id: str, version: int) -> ExecutionManual:
        with self._transaction(write=False) as registry:
            return registry.get(manual_id, version)

    def current(self, manual_id: str) -> ExecutionManual:
        with self._transaction(write=False) as registry:
            return registry.current(manual_id)

    def get_active(self, manual_id: str) -> ExecutionManual:
        with self._transaction(write=False) as registry:
            return registry.get_active(manual_id)

    def submit(self, draft: ExecutionManual) -> ExecutionManual:
        with self._transaction(write=True) as registry:
            return registry.submit(draft)

    def reject(self, candidate: ExecutionManual, reason: str) -> None:
        with self._transaction(write=True) as registry:
            registry.reject(candidate, reason)

    def promote_validated(self, candidate: ExecutionManual, evaluation) -> None:
        with self._transaction(write=True) as registry:
            registry.promote_validated(candidate, evaluation)

    def mark_needs_recheck(self, manual_id: str, reason: str) -> None:
        with self._transaction(write=True) as registry:
            registry.mark_needs_recheck(manual_id, reason)

    def status(self, manual_id: str, version: int) -> str:
        with self._transaction(write=False) as registry:
            return registry.status(manual_id, version)
