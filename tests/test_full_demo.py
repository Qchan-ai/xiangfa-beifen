from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dihong.core.full_demo import (
    adversarial_mutations_detected,
    run_full_demo,
    verify_document,
)


class FullArtifactTests(unittest.TestCase):
    def test_unified_demo_and_independent_verification_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            summary = run_full_demo(temporary)
            self.assertEqual(summary["status"], "PASS")
            self.assertEqual(summary["verification"], "PASS")
            self.assertEqual(summary["checks"], 16)
            document = json.loads((Path(temporary) / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(all(verify_document(document).values()))
            self.assertTrue(adversarial_mutations_detected(document))
            self.assertFalse(document["gradients"]["training_executed"])
            self.assertEqual(document["resources"]["samples"], 4)


if __name__ == "__main__":
    unittest.main()
