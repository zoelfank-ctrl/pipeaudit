import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from pipeaudit.repair import apply_edits, repair_script


class TestRepair(unittest.TestCase):
    def test_apply_edits_byte_offsets(self):
        src = "abc fit(X, y)\n"
        start = src.encode().index(b"X")
        end = start + 1
        out = apply_edits(src, [{"start": start, "end": end, "replacement": "X[tr]"}])
        self.assertEqual(out, "abc fit(X[tr], y)\n")

    def test_highdim_repair_verified(self):
        out = os.path.join(tempfile.mkdtemp(), "repaired.py")
        res = repair_script(os.path.join(EX, "highdim_leak.py"), out=out, seeds=[0, 1], verify=True, metric="roc_auc")
        self.assertTrue(res["changed"])
        self.assertTrue(os.path.exists(out))
        self.assertIn(".fit(X[tr], y[tr])", res["diff"])
        self.assertEqual(len(res["applied"]), 1)
        edits = res["applied"][0]["edits"]
        self.assertEqual([(e["before"], e["after"]) for e in edits], [("X", "X[tr]"), ("y", "y[tr]")])
        v = res["verification"]
        self.assertTrue(v["ran"])
        self.assertEqual(v["contaminated_events_after"], 0)
        self.assertEqual(v["residual_delta"], 0.0)
        self.assertTrue(v["verified"])
        self.assertLess(v["repaired_mean"], v["baseline_mean"])

    def test_scaler_repair_verified(self):
        out = os.path.join(tempfile.mkdtemp(), "scaler_repaired.py")
        res = repair_script(os.path.join(EX, "scaler_leak.py"), out=out, seeds=[0], verify=True)
        self.assertTrue(res["changed"])
        self.assertIn(".fit(X[tr])", res["diff"])
        self.assertTrue(res["verification"]["verified"])

    def test_duplicate_not_repairable(self):
        out = os.path.join(tempfile.mkdtemp(), "dup_repaired.py")
        res = repair_script(os.path.join(EX, "duplicate_leak.py"), out=out, seeds=[0], verify=False)
        self.assertFalse(res["changed"])
        self.assertFalse(os.path.exists(out))
        self.assertEqual(len(res["skipped"]), 2)
        self.assertIn("concatenat", " ".join(s["reason"] for s in res["skipped"]).lower() + " " + res["skipped"][0]["reason"].lower())

    def test_clean_no_repair(self):
        res = repair_script(os.path.join(EX, "highdim_clean.py"), out=os.path.join(tempfile.mkdtemp(), "x.py"), seeds=[0])
        self.assertFalse(res["changed"])
        self.assertEqual(res["applied"], [])


if __name__ == "__main__":
    unittest.main()
