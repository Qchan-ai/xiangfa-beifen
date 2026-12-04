"""Audit and package the complete current native Dihong engineering tree."""

from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
import zipfile

from package_release import ARTIFACTS, ROOT, digest, manifest_entry, project_files

OUTPUT = ROOT.parent / "dihong_native_full.zip"
HISTORICAL_MODULES = {"test_native", "test_prototype", "test_benchmark"}
# Runtime model code must not construct a client or launch another model process.
BLOCKED_RUNTIME_IMPORTS = {
    "openai", "anthropic", "transformers", "openrouter", "requests", "httpx",
    "urllib", "urllib3", "aiohttp", "socket", "subprocess",
}


def imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def main() -> int:
    before = {
        entry["path"].replace("\\", "/"): entry
        for entry in json.loads(
            (ARTIFACTS / "before_full_mechanisms_manifest.json").read_text(encoding="utf-8")
        )["files"]
    }
    current_paths = [
        path for path in project_files() if "artifacts" not in path.relative_to(ROOT).parts
    ]
    current = {entry["path"]: entry for entry in map(manifest_entry, current_paths)}
    changes = {
        "baseline": "artifacts/before_full_mechanisms_manifest.json",
        "added": sorted(set(current) - set(before)),
        "modified": sorted(
            path for path in set(current) & set(before)
            if current[path]["sha256"] != before[path]["sha256"]
        ),
        "unchanged": sorted(
            path for path in set(current) & set(before)
            if current[path]["sha256"] == before[path]["sha256"]
        ),
        "deleted": sorted(set(before) - set(current)),
    }
    changes["counts"] = {
        key: len(changes[key]) for key in ("added", "modified", "unchanged", "deleted")
    }
    (ARTIFACTS / "full_changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    source_paths = [
        path for path in project_files()
        if path.suffix == ".py" and path.relative_to(ROOT).parts[0] in {"src", "tests", "scripts"}
    ]
    numpy_imports: list[str] = []
    blocked_runtime_imports: list[dict[str, str]] = []
    for path in source_paths:
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        roots = imported_roots(tree)
        if "numpy" in roots:
            numpy_imports.append(relative)
        if relative.startswith("src/"):
            blocked_runtime_imports.extend(
                {"path": relative, "import": name}
                for name in sorted(roots & BLOCKED_RUNTIME_IMPORTS)
            )

    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    runtime_dependencies = list(project["dependencies"])
    sys.path.insert(0, str(ROOT / "src"))
    from dihong.core.full_demo import verify_document

    artifact_path = ARTIFACTS / "full_demo" / "result.json"
    document = json.loads(artifact_path.read_text(encoding="utf-8"))
    artifact_checks = verify_document(document)
    artifact_verification = json.loads(
        (artifact_path.parent / "verification.json").read_text(encoding="utf-8")
    )
    raw_tests = (ARTIFACTS / "full_current_tests.txt").read_text(encoding="utf-8")
    matches = re.findall(r"^test_\w+ \((test_[^.]+)\.", raw_tests, flags=re.MULTILINE)
    historical_tests = sum(name in HISTORICAL_MODULES for name in matches)
    current_tests = len(matches) - historical_tests
    total_match = re.search(r"Ran (\d+) tests", raw_tests)
    total_tests = int(total_match.group(1)) if total_match else -1
    tests_ok = (
        total_tests == len(matches) == 114
        and current_tests == 84
        and historical_tests == 30
        and "\nOK\n" in raw_tests
    )
    artifact_ok = (
        all(artifact_checks.values())
        and len(artifact_checks) == 16
        and artifact_verification["status"] == "PASS"
        and artifact_verification["adversarial_mutations_detected"] is True
        and document["gradients"]["training_executed"] is False
    )
    local_summary = json.loads(
        (ARTIFACTS / "local_model_import" / "summary.json").read_text(encoding="utf-8")
    )
    local_ok = (
        len(local_summary["verification"]) == 8
        and all(local_summary["verification"].values())
        and local_summary["imported_real_parameters"] == 2176
        and local_summary["capability_layers"] == 20
        and local_summary["native_task_ready_layers"] == 0
    )
    audit_ok = (
        not numpy_imports
        and not blocked_runtime_imports
        and not runtime_dependencies
        and project["version"] == "0.7.0"
        and tests_ok
        and artifact_ok
        and local_ok
    )
    release_manifest = {
        "schema": "dihong.native-full-release.v1",
        "version": "0.7.0",
        "status": "PASS" if audit_ok else "FAIL",
        "scope": "small-shape native mechanisms; no training or full-model quality claim",
        "current_acceptance": {
            "current_mechanism_tests": current_tests,
            "independent_artifact_checks": len(artifact_checks),
            "adversarial_mutation_families": 7,
            "training_executed": False,
            "local_import_checks": len(local_summary["verification"]),
            "real_imported_parameters": local_summary["imported_real_parameters"],
            "capability_layers": local_summary["capability_layers"],
            "native_task_ready_layers": local_summary["native_task_ready_layers"],
        },
        "historical_tests_not_counted": historical_tests,
        "full_regression_total": total_tests,
        "source_files_parsed": len(source_paths),
        "runtime_dependencies": runtime_dependencies,
        "numpy_imports": numpy_imports,
        "blocked_runtime_imports": blocked_runtime_imports,
        "changes": changes["counts"],
        "current_files": list(current.values()),
        "required_results": {
            "full_regression": "artifacts/full_current_tests.txt",
            "demo": "artifacts/full_demo/result.json",
            "independent_verification": "artifacts/full_demo/verification.json",
            "changes": "artifacts/full_changes.json",
            "local_import": "artifacts/local_model_import/summary.json",
        },
    }
    (ARTIFACTS / "full_release_manifest.json").write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not audit_ok:
        print(json.dumps(release_manifest, ensure_ascii=False, indent=2))
        return 1

    files = [
        path for path in project_files()
        if path.name not in {"full_release_verification.json", "full_release_output.txt"}
    ]
    with zipfile.ZipFile(OUTPUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, arcname=f"dihong/{path.relative_to(ROOT).as_posix()}")
    with zipfile.ZipFile(OUTPUT) as archive:
        corrupt = archive.testzip()
        names = archive.namelist()
        required = [
            "dihong/src/dihong/core/model.py",
            "dihong/src/dihong/core/composition.py",
            "dihong/src/dihong/core/weight_import.py",
            "dihong/src/dihong/core/model_primitives.py",
            "dihong/src/dihong/core/capabilities.py",
            "dihong/src/dihong/core/planner.py",
            "dihong/src/dihong/core/training.py",
            "dihong/src/dihong/core/pool.py",
            "dihong/src/dihong/core/runtime.py",
            "dihong/src/dihong/core/persistence.py",
            "dihong/tests/test_model.py",
            "dihong/tests/test_full_demo.py",
            "dihong/tests/test_weight_import.py",
            "dihong/tests/test_model_primitives.py",
            "dihong/tests/test_capabilities.py",
            "dihong/artifacts/full_demo/result.json",
            "dihong/artifacts/full_demo/verification.json",
            "dihong/artifacts/full_current_tests.txt",
            "dihong/artifacts/local_model_import/summary.json",
            "dihong/artifacts/local_model_import/imported_parameters.json",
            "dihong/artifacts/local_model_import/natural_row_plans.json",
            "dihong/artifacts/local_model_import/primitive_smoke.json",
            "dihong/artifacts/local_model_import/capability_catalog.json",
            "dihong/artifacts/full_release_manifest.json",
            "dihong/README.md",
            "dihong/VERIFICATION.md",
            "dihong/LOCAL_MODEL_CAPABILITY_MAP.md",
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
        "current_mechanism_tests": current_tests,
        "historical_tests_not_counted": historical_tests,
        "full_regression_total": total_tests,
        "artifact_checks": len(artifact_checks),
        "local_import_checks": len(local_summary["verification"]),
        "real_imported_parameters": local_summary["imported_real_parameters"],
        "capability_layers": local_summary["capability_layers"],
        "native_task_ready_layers": local_summary["native_task_ready_layers"],
        "runtime_dependencies": runtime_dependencies,
        "numpy_imports": numpy_imports,
        "blocked_runtime_imports": blocked_runtime_imports,
        "training_executed": False,
        "changes": changes["counts"],
    }
    (ARTIFACTS / "full_release_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(verification, ensure_ascii=False, indent=2))
    return 0 if verification["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
