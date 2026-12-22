import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from pipeaudit.cli import main


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def run_cli(self, args):
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(args)
        return code, out.getvalue(), err.getvalue()

    def test_scan_json_and_gate(self):
        j = os.path.join(self.tmp, "scan.json")
        code, out, err = self.run_cli(["scan", os.path.join(EX, "highdim_leak.py"), "--json", j])
        self.assertEqual(code, 0)
        self.assertIn("1 confirmed defect", out)
        with open(j, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["summary"]["confirmed_defects"], 1)
        self.assertEqual(len(rep["runtime"]["defects"]), 1)
        self.assertEqual(rep["runtime"]["defects"][0]["operator"], "SelectKBest")
        # gate
        code, _, _ = self.run_cli(["scan", os.path.join(EX, "highdim_leak.py"), "--fail-on", "high"])
        self.assertEqual(code, 1)
        code, _, _ = self.run_cli(["scan", os.path.join(EX, "highdim_clean.py"), "--fail-on", "high"])
        self.assertEqual(code, 0)

    def test_scan_static_only(self):
        md = os.path.join(self.tmp, "scan.md")
        code, out, _ = self.run_cli(
            ["scan", os.path.join(EX, "highdim_leak.py"), "--static-only", "--md", md]
        )
        self.assertEqual(code, 0)
        self.assertIn("skipped (--static-only)", out)
        self.assertTrue(os.path.exists(md))
        with open(md, encoding="utf-8") as f:
            self.assertIn("PipeAudit scan report", f.read())

    def test_quantify_json(self):
        j = os.path.join(self.tmp, "quant.json")
        md = os.path.join(self.tmp, "quant.md")
        code, out, _ = self.run_cli(
            [
                "quantify",
                os.path.join(EX, "highdim_leak.py"),
                "--metric",
                "roc_auc",
                "--seeds",
                "0-1",
                "--json",
                j,
                "--md",
                md,
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("Counterfactual", out)
        with open(j, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["metric"], "roc_auc")
        self.assertEqual(rep["seeds"], [0, 1])
        self.assertEqual(len(rep["defects"]), 1)
        self.assertGreater(rep["defects"][0]["counterfactual_delta"]["mean"], 0.02)
        self.assertTrue(os.path.exists(md))

    def test_repair_json(self):
        out_py = os.path.join(self.tmp, "rep.py")
        j = os.path.join(self.tmp, "rep.json")
        code, out, _ = self.run_cli(
            [
                "repair",
                os.path.join(EX, "highdim_leak.py"),
                "--out",
                out_py,
                "--seeds",
                "0",
                "--json",
                j,
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("VERIFIED", out)
        self.assertTrue(os.path.exists(out_py))
        with open(j, encoding="utf-8") as f:
            rep = json.load(f)
        self.assertTrue(rep["verification"]["verified"])
        self.assertEqual(rep["verification"]["residual_delta"], 0.0)

    def test_missing_file_returns_2(self):
        code, _, err = self.run_cli(["quantify", os.path.join(self.tmp, "nope.py")])
        self.assertEqual(code, 2)
        self.assertIn("pipeaudit:", err)


if __name__ == "__main__":
    unittest.main()
