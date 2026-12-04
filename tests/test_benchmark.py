from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dihong.benchmark import (
    bootstrap_median_difference,
    build_parts,
    generate_workload,
    oracle_self_test,
    prediction_oracle,
    run_benchmark,
)
from dihong.process import process_memory_sample


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        config = json.loads((ROOT / "config" / "bootstrap.json").read_text(encoding="utf-8"))
        self.parts = build_parts(config)

    def test_workload_is_deterministic_and_covers_all_classes(self) -> None:
        first = generate_workload(self.parts.knowledge, 30, 0.25)
        second = generate_workload(self.parts.knowledge, 30, 0.25)
        self.assertEqual(first, second)
        self.assertEqual({item["reference"]["label"] for item in first}, {"low", "mid", "high"})
        self.assertTrue(all(item["reference"]["margin"] >= 0.25 for item in first))

    def test_oracle_has_equivalent_and_incorrect_counterexamples(self) -> None:
        item = generate_workload(self.parts.knowledge, 1, 0.25)[0]
        checks = oracle_self_test(item["reference"], 1e-12)
        self.assertTrue(all(checks.values()))
        actual = {
            **item["reference"],
            "audit_passed": True,
            "knowledge_usage": [{"ablated": False}],
        }
        self.assertTrue(prediction_oracle(item["reference"], actual, 1e-12, True)[0])
        actual["audit_passed"] = False
        self.assertFalse(prediction_oracle(item["reference"], actual, 1e-12, True)[0])

    def test_paired_bootstrap_is_reproducible(self) -> None:
        first = bootstrap_median_difference([3.0, 4.0, 5.0], [2.0, 3.0, 4.0], 100, 7)
        second = bootstrap_median_difference([3.0, 4.0, 5.0], [2.0, 3.0, 4.0], 100, 7)
        self.assertEqual(first, second)
        self.assertEqual(first["median_difference"], 1.0)
        self.assertEqual(first["bootstrap_95_interval"], [1.0, 1.0])
        self.assertEqual(first["raw_paired_differences"], [1.0, 1.0, 1.0])

    def test_process_memory_sampler_returns_real_windows_counters(self) -> None:
        sample = process_memory_sample()
        self.assertIn("supported", sample)
        if sample["supported"]:
            self.assertGreater(sample["working_set_bytes"], 0)
            self.assertGreaterEqual(sample["peak_working_set_bytes_lifetime"], sample["working_set_bytes"])

    def test_small_end_to_end_baseline_preserves_all_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "baseline"
            summary = run_benchmark(ROOT, output, samples=9, bootstrap_resamples=50)
            self.assertEqual(summary["status"], "BASELINE_ESTABLISHED")
            self.assertEqual(summary["warmup_invalid_count"], 0)
            raw = [json.loads(line) for line in (output / "raw_samples.jsonl").read_text(encoding="utf-8").splitlines()]
            warmup = [json.loads(line) for line in (output / "warmup_samples.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(raw), 36)
            self.assertEqual(len(warmup), 20)
            self.assertTrue(all(record["valid"] for record in raw + warmup))
            self.assertEqual([record["execution_sequence"] for record in raw], list(range(1, 37)))
            reuse = next(item for item in summary["experiments"] if item["experiment"] == "knowledge_reuse")
            self.assertEqual(reuse["baseline"]["knowledge"]["load_count"], 9)
            self.assertEqual(reuse["baseline"]["knowledge"]["hit_count"], 0)
            self.assertEqual(reuse["candidate"]["knowledge"]["load_count"], 1)
            self.assertEqual(reuse["candidate"]["knowledge"]["hit_count"], 8)
            self.assertEqual(reuse["excluded_pair_count"], 0)
            for filename in ("contract.json", "workload.json", "summary.json"):
                json.loads((output / filename).read_text(encoding="utf-8"))
            self.assertTrue((output / "REPORT.md").is_file())
            from verify_benchmark_artifacts import verify
            self.assertEqual(verify(output)["status"], "PASS")
            with self.assertRaises(FileExistsError):
                run_benchmark(ROOT, output, samples=9, bootstrap_resamples=50)


if __name__ == "__main__":
    unittest.main()
