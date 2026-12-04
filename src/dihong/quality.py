from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class QualityGateError(RuntimeError):
    def __init__(self, node_id: str, reports: list[dict[str, Any]]):
        super().__init__(f"Quality gate rejected agenda node: {node_id}")
        self.node_id = node_id
        self.reports = reports


@dataclass(frozen=True)
class GateReport:
    gate_what: str
    checked_n: int
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_what": self.gate_what,
            "checked_n": self.checked_n,
            "passed": self.passed and self.checked_n > 0,
            "detail": self.detail,
        }


def _numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        found: list[float] = []
        for item in value.values():
            found.extend(_numbers(item))
        return found
    if isinstance(value, (list, tuple)):
        found = []
        for item in value:
            found.extend(_numbers(item))
        return found
    return []


def non_empty_gate(result: Any, _: Any) -> GateReport:
    value = result.value
    empty = value is None or value == "" or value == [] or value == {} or value == ()
    checked_n = 0 if empty else 1
    return GateReport("non_empty_output", checked_n, not empty, "empty outputs cannot pass")


def finite_numeric_gate(result: Any, _: Any) -> GateReport:
    import math

    numbers = _numbers(result.value)
    passed = bool(numbers) and all(math.isfinite(number) for number in numbers)
    return GateReport("finite_numeric_output", len(numbers), passed, "all numeric leaves must be finite")


def knowledge_participation_gate(result: Any, contract: Any) -> GateReport:
    required = [ref for ref in contract.recall.refs if ref.required]
    usage = {
        (item.get("slice_id"), item.get("version")): item
        for item in result.knowledge_usage
    }
    missing = [ref for ref in required if (ref.slice_id, ref.version) not in usage]
    ablated = [
        ref for ref in required
        if usage.get((ref.slice_id, ref.version), {}).get("ablated", False)
    ]
    passed = bool(required) and not missing and not ablated
    detail = f"missing={len(missing)}, ablated={len(ablated)}; parameter evidence is mandatory"
    return GateReport("knowledge_parameter_participation", len(required), passed, detail)


def audit_pass_gate(result: Any, _: Any) -> GateReport:
    value = result.value if isinstance(result.value, dict) else {}
    checked_n = int(value.get("checked_n", 0))
    passed = bool(value.get("passed", False))
    return GateReport("domain_audit_pass", checked_n, passed, str(value.get("detail", "audit failed")))


GATES = {
    "non_empty": non_empty_gate,
    "finite_numeric": finite_numeric_gate,
    "knowledge_participation": knowledge_participation_gate,
    "audit_pass": audit_pass_gate,
}


def run_gates(names: tuple[str, ...], result: Any, contract: Any) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for name in names:
        if name not in GATES:
            raise QualityGateError("unknown", [{"gate_what": name, "checked_n": 0, "passed": False, "detail": "unknown gate"}])
        reports.append(GATES[name](result, contract).to_dict())
    return reports


def reports_passed(reports: list[dict[str, Any]]) -> bool:
    return bool(reports) and all(item["passed"] and item["checked_n"] > 0 for item in reports)
