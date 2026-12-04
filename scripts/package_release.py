"""Build and independently verify the complete current Dihong engineering package."""

from __future__ import annotations

import ast
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT.parent / "dihong_core_short_meeting.zip"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_files() -> list[Path]:
    return sorted(
        (
            path
            for path in ROOT.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix not in {".pyc", ".tmp"}
            and ".git" not in path.parts
        ),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )


def manifest_entry(path: Path) -> dict:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def main() -> int:
    before_path = ARTIFACTS / "before_core_manifest.json"
    before = {entry["path"]: entry for entry in json.loads(before_path.read_text(encoding="utf-8"))["files"]}
    current_paths = [
        path
        for path in project_files()
        if "artifacts" not in path.relative_to(ROOT).parts
    ]
    current = {entry["path"]: entry for entry in map(manifest_entry, current_paths)}
    changes = {
        "baseline": "artifacts/before_core_manifest.json",
        "added": sorted(set(current) - set(before)),
        "modified": sorted(
            path for path in set(current) & set(before) if current[path]["sha256"] != before[path]["sha256"]
        ),
        "unchanged": sorted(
            path for path in set(current) & set(before) if current[path]["sha256"] == before[path]["sha256"]
        ),
        "deleted": sorted(set(before) - set(current)),
    }
    changes["counts"] = {key: len(changes[key]) for key in ("added", "modified", "unchanged", "deleted")}
    (ARTIFACTS / "core_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    source_paths = [
        path
        for path in project_files()
        if path.suffix == ".py"
        and path.relative_to(ROOT).parts[0] in {"src", "tests", "scripts"}
    ]
    numpy_imports: list[str] = []
    for path in source_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "numpy" for alias in node.names):
                numpy_imports.append(path.relative_to(ROOT).as_posix())
            if isinstance(node, ast.ImportFrom) and node.module == "numpy":
                numpy_imports.append(path.relative_to(ROOT).as_posix())
    if numpy_imports:
        raise RuntimeError(f"numpy imports are forbidden: {numpy_imports}")

    release_manifest = {
        "schema": "dihong.core-release.v1",
        "version": "0.4.0",
        "source_files_parsed": len(source_paths),
        "numpy_imports": numpy_imports,
        "changes": changes["counts"],
        "required_results": {
            "core_tests": "artifacts/core_final_tests.txt",
            "full_regression": "artifacts/core_full_regression.txt",
            "demo": "artifacts/core_demo/result.json",
            "independent_verification": "artifacts/core_demo/verification.json",
        },
    }
    (ARTIFACTS / "core_release_manifest.json").write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    files = [path for path in project_files() if path.name != "core_release_verification.json"]
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, arcname=f"dihong/{path.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(OUTPUT) as archive:
        corrupt = archive.testzip()
        names = archive.namelist()
        required = [
            "dihong/src/dihong/core/contracts.py",
            "dihong/src/dihong/core/meeting.py",
            "dihong/tests/test_core.py",
            "dihong/artifacts/core_demo/result.json",
            "dihong/artifacts/core_demo/verification.json",
            "dihong/CORE_SHORT_MEETING.md",
        ]
        missing = [name for name in required if name not in names]
        entry_count = len(names)
    verification = {
        "status": "PASS" if corrupt is None and not missing else "FAIL",
        "zip": str(OUTPUT),
        "entries": entry_count,
        "bytes": OUTPUT.stat().st_size,
        "sha256": digest(OUTPUT),
        "crc_error": corrupt,
        "missing_required_entries": missing,
        "source_files_parsed": len(source_paths),
        "numpy_imports": numpy_imports,
        "changes": changes["counts"],
    }
    (ARTIFACTS / "core_release_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    return 0 if verification["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
