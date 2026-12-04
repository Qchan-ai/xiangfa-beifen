"""Package the dynamic-manual increment without mixing legacy tests into acceptance."""

from __future__ import annotations

import ast
import json
import zipfile

from package_release import ARTIFACTS, ROOT, digest, manifest_entry, project_files

OUTPUT = ROOT.parent / "dihong_dynamic_manual.zip"


def main() -> int:
    before = {
        entry["path"]: entry
        for entry in json.loads((ARTIFACTS / "before_manual_manifest.json").read_text(encoding="utf-8"))["files"]
    }
    current_paths = [
        path for path in project_files() if "artifacts" not in path.relative_to(ROOT).parts
    ]
    current = {entry["path"]: entry for entry in map(manifest_entry, current_paths)}
    changes = {
        "baseline": "artifacts/before_manual_manifest.json",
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
    (ARTIFACTS / "manual_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    source_paths = [
        path
        for path in project_files()
        if path.suffix == ".py" and path.relative_to(ROOT).parts[0] in {"src", "tests", "scripts"}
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
        "schema": "dihong.dynamic-manual-release.v1",
        "version": "0.5.0",
        "current_acceptance": {"manual_contract_tests": 7, "independent_artifact_checks": 11},
        "legacy_tests_in_acceptance": 0,
        "source_files_parsed": len(source_paths),
        "numpy_imports": numpy_imports,
        "changes": changes["counts"],
        "required_results": {
            "manual_tests": "artifacts/manual_current_tests.txt",
            "demo": "artifacts/manual_demo/result.json",
            "independent_verification": "artifacts/manual_demo/verification.json",
        },
    }
    (ARTIFACTS / "manual_release_manifest.json").write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    files = [path for path in project_files() if path.name != "manual_release_verification.json"]
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, arcname=f"dihong/{path.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(OUTPUT) as archive:
        corrupt = archive.testzip()
        names = archive.namelist()
        required = [
            "dihong/src/dihong/core/manual.py",
            "dihong/src/dihong/core/manual_demo.py",
            "dihong/tests/test_manual.py",
            "dihong/tests/verify_manual_artifact.py",
            "dihong/artifacts/manual_demo/result.json",
            "dihong/artifacts/manual_demo/verification.json",
            "dihong/DYNAMIC_MANUAL.md",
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
        "legacy_tests_in_acceptance": 0,
        "changes": changes["counts"],
    }
    (ARTIFACTS / "manual_release_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    return 0 if verification["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
