"""Non-empty, auditable quality gates with an explicit task oracle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from dihong.core.contracts import PackageContract, PackageResult


@dataclass(frozen=True)
class GateReport:
    gate_what: str
    checked_n: int
    passed: bool
    details: str

    def to_dict(self) -> dict:
        return {
            "gate_what": self.gate_what,
            "checked_n": self.checked_n,
            "passed": self.passed,
            "details": self.details,
        }


def _numeric_values(value: Any) -> tuple[float, ...]:
    if isinstance(value, bool):
        return ()
    if isinstance(value, (int, float)):
        return (float(value),)
    if isinstance(value, Mapping):
        return tuple(item for child in value.values() for item in _numeric_values(child))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(item for child in value for item in _numeric_values(child))
    return ()


def _nonempty_count(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (Mapping, Sequence)) and not isinstance(value, (str, bytes)):
        return len(value)
    return 1


def _matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _matches(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        return (
            isinstance(actual, Sequence)
            and not isinstance(actual, (str, bytes))
            and len(actual) == len(expected)
            and all(_matches(a, e) for a, e in zip(actual, expected, strict=True))
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and math.isclose(actual, expected, abs_tol=1e-9)
    return actual == expected


def evaluate_quality(
    contract: PackageContract,
    result: PackageResult,
    expected: Mapping[str, Any] | None,
) -> tuple[GateReport, ...]:
    reports: list[GateReport] = []
    for gate in contract.quality_gates:
        if gate == "non_empty":
            count = _nonempty_count(result.value)
            reports.append(GateReport(gate, count, count > 0, "result value must be non-empty"))
        elif gate == "finite_numeric":
            values = _numeric_values({"value": result.value, "state": result.state})
            passed = bool(values) and all(math.isfinite(value) for value in values)
            reports.append(GateReport(gate, len(values), passed, "all numeric outputs must be finite"))
        elif gate == "knowledge_version":
            actual = {(use.ref.knowledge_id, use.ref.version) for use in result.knowledge_usage}
            expected_keys = {(ref.knowledge_id, ref.version) for ref in contract.knowledge_refs}
            count = len(expected_keys)
            reports.append(
                GateReport(
                    gate,
                    count,
                    count > 0 and actual == expected_keys,
                    "every declared knowledge id/version must have a real activation",
                )
            )
        elif gate == "task_oracle":
            passed = False
            if expected is not None:
                passed = all(
                    key in {"value", "state"} and _matches(getattr(result, key), value)
                    for key, value in expected.items()
                ) and bool(expected)
            reports.append(
                GateReport(gate, 1 if expected else 0, passed, "independent task expectation must match")
            )
        elif gate == "depth_honored":
            actual_depth = result.metrics.get("depth")
            reports.append(
                GateReport(gate, 1, actual_depth == contract.depth, "executed depth must equal contract depth")
            )
        else:
            reports.append(GateReport(gate, 0, False, "unknown quality gate"))
    return tuple(reports)


def quality_passed(reports: Sequence[GateReport]) -> bool:
    return bool(reports) and all(report.checked_n > 0 and report.passed for report in reports)
