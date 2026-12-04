from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import AgendaNode
from .experts import build_bootstrap_experts
from .knowledge import KnowledgePool, KnowledgeSlice
from .meeting import EventLog, ExpertRegistry, MeetingResult, MeetingRunner
from .storage import VersionedJsonWriter


@dataclass
class Runtime:
    config: dict[str, Any]
    pool: KnowledgePool
    registry: ExpertRegistry
    event_log: EventLog
    runner: MeetingRunner
    writer: VersionedJsonWriter


def create_runtime(config_path: Path, output_dir: Path, allow_ablation: bool = False) -> Runtime:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    pool_config = config.get("pool", {})
    pool = KnowledgePool(
        active_budget_bytes=pool_config.get("active_budget_bytes"),
        per_expert_claim_parameters=pool_config.get("per_expert_claim_parameters"),
        protection_window_s=float(pool_config.get("protection_window_s", 0.0)),
        allow_ablation=allow_ablation,
    )
    for item in config["knowledge"]:
        pool.register(KnowledgeSlice.from_dict(item))
    knowledge = config["knowledge"][0]
    registry = ExpertRegistry()
    for expert in build_bootstrap_experts(
        pool,
        knowledge["slice_id"],
        knowledge["version"],
        float(config["minimum_margin"]),
    ):
        registry.register(expert)
    output_dir.mkdir(parents=True, exist_ok=True)
    event_log = EventLog(output_dir / "events.jsonl", meeting_id=uuid.uuid4().hex)
    runner = MeetingRunner(registry, event_log, pool=pool)
    writer = VersionedJsonWriter(output_dir / "delivery.json", owner="delivery")
    return Runtime(config, pool, registry, event_log, runner, writer)


def make_agenda(features: list[float]) -> list[AgendaNode]:
    """One task-specific dependency graph, not a mandatory pipeline for all tasks."""
    return [
        AgendaNode(
            node_id="check",
            capability="validate_numeric_features",
            inputs={"features": features},
            gates=("non_empty", "finite_numeric"),
        ),
        AgendaNode(
            node_id="classify",
            capability="classify_numeric_features",
            inputs={"features": {"$from": "check", "path": "features"}},
            depends_on=("check",),
            gates=("non_empty", "finite_numeric"),
        ),
        AgendaNode(
            node_id="audit",
            capability="audit_prediction",
            inputs={"prediction": {"$from": "classify"}},
            depends_on=("classify",),
            gates=("non_empty", "finite_numeric", "audit_pass"),
        ),
    ]


def run_short_meeting(
    config_path: Path,
    features: list[float],
    output_dir: Path,
) -> tuple[Runtime, MeetingResult, dict[str, Any]]:
    runtime = create_runtime(config_path, output_dir)
    result = runtime.runner.run("classify a numeric feature vector", make_agenda(features), final_node="audit")
    result.save(output_dir / "result.json")
    classifier = result.assert_active("classify")
    audit = result.assert_active("audit")
    delivery = runtime.writer.commit(
        owner="delivery",
        expected_base_version=0,
        payload={
            "meeting_id": result.meeting_id,
            "label": audit.value["label"],
            "audit_passed": audit.value["passed"],
            "prediction": classifier.value,
            "evidence": classifier.evidence,
            "knowledge_usage": classifier.knowledge_usage,
        },
    )
    return runtime, result, delivery


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Dihong short-meeting numerical MVP")
    parser.add_argument("--config", type=Path, default=Path("config/bootstrap.json"))
    parser.add_argument("--features", type=float, nargs="+", default=[0.8, 0.2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path("artifacts") / f"demo_{stamp}"
    runtime, result, delivery = run_short_meeting(args.config, args.features, output)
    summary = {
        "meeting_id": result.meeting_id,
        "label": result.final_value["label"],
        "audit_passed": result.final_value["passed"],
        "order": result.order,
        "duration_ms_measured": result.duration_ms,
        "knowledge_pool": runtime.pool.stats(),
        "quality_gates": result.gate_reports,
        "delivery_version": delivery["version"],
        "output_directory": str(output.resolve()),
        "scope": "Numerical mechanism MVP; not an LLM and not a trained capability demonstration.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
