from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class WriteConflict(RuntimeError):
    pass


class WriteOwnershipError(RuntimeError):
    pass


class VersionedJsonWriter:
    """Single-process, single-owner JSON writer with optimistic base-version checks."""

    def __init__(self, path: Path, owner: str) -> None:
        self.path = Path(path)
        self.owner = owner
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        return json.loads(self.path.read_text(encoding="utf-8"))

    def current_version(self) -> int:
        envelope = self._read()
        return 0 if envelope is None else int(envelope["version"])

    def commit(self, owner: str, expected_base_version: int, payload: Any) -> dict[str, Any]:
        if owner != self.owner:
            raise WriteOwnershipError(f"Only {self.owner!r} may perform the final write")
        with self._lock:
            current = self.current_version()
            if current != expected_base_version:
                raise WriteConflict(f"Base version mismatch: expected {expected_base_version}, current {current}")
            envelope = {
                "version": current + 1,
                "base_version": current,
                "writer": owner,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "payload": payload,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(envelope, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                if temporary.exists():
                    temporary.unlink()
            readback = self._read()
            if readback != envelope:
                raise RuntimeError("Write readback differs from the committed envelope")
            return envelope
