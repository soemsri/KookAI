"""Check report verdicts without changing the recorded measurements."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import render


class Report(unittest.TestCase):
    def fixture(self, recheck, context_cases=()):
        with TemporaryDirectory() as d, patch.object(render, "ROOT", Path(d)):
            root = Path(d)
            (root / "install.status").write_text("ready")
            rows = [{"test":"Context · 1,048,704","pass":False,"error":"RuntimeError: stream error"},
                    {"test":"Vision · 50 images","pass":False,"sample":"Red"},
                    {"test":"Vision · 1 image","pass":True,"sample":"Blue"}]
            (root / "results.json").write_text(json.dumps({"state":"complete-with-failures","rows":rows+list(context_cases)}))
            if recheck:
                (root / "supplement.json").write_text(json.dumps({"rows":[{"test":"Context · over-limit recheck","pass":True}]}))
            (root / "desktop-ui-check.json").write_text(json.dumps({"test":"Web chat","pass":None,"detail":"not observed"}))
            render.main()
            return json.loads((root / "evidence.json").read_bytes()), (root / "report.html").read_text(encoding="utf-8")

    def test_recheck_supersedes_only_measurement_error(self):
        summary, html = self.fixture(True)
        self.assertEqual((summary["passed"],summary["failed"],summary["assessed"],summary["total"]),(2,1,3,5))
        self.assertEqual(summary["unverified"],["Web chat"])
        self.assertEqual(summary["superseded"],["Context · 1,048,704"])
        self.assertIn("ตัววัดเดิมผิด",html)
        self.assertIs(summary["rows"][0]["pass"],False)

    def test_original_failure_preserved_without_recheck(self):
        summary, _ = self.fixture(False)
        self.assertEqual((summary["passed"],summary["failed"],summary["assessed"],summary["total"]),(1,2,3,4))
        self.assertFalse(summary["superseded"])

    def test_only_verified_input_and_observed_output_count_toward_window(self):
        r={"test":"Context · exact window","pass":True,"context_verified":1048575,"prompt_tokens":1048575,"completion_tokens":1,"ttft_s":700}
        bad=dict(r,test="bad retrieval",prompt_tokens=2000000,context_verified=2000000,**{"pass":False})
        summary, _ = self.fixture(True,[r,bad])
        self.assertEqual(summary["max_verified_window_tokens"],1048576)
        self.assertEqual(summary["max_verified_window_case"],r["test"])


if __name__ == "__main__":
    unittest.main()
