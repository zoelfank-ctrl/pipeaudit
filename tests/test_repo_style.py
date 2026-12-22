"""Regression tests over repository-style scripts (train_test_split + Pipeline).

Each script in ``examples/repo_style/`` mimics a public ML tutorial / repo idiom.
The tests pin the expected audit outcome (static candidates, confirmed defects,
counterfactual reference and repair verification) so that future changes to the
front end or the ledger cannot silently regress them.
"""

import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RS = os.path.join(ROOT, "examples", "repo_style")

from pipeaudit.counterfactual import quantify_script
from pipeaudit.frontend import scan_script
from pipeaudit.ledger import run_script
from pipeaudit.repair import repair_script

EXPECTED = {
    "pipeline_make_leak.py": {
        "static": 2,
        "defects": [
            ("StandardScaler", "full_data_scaling"),
            ("LogisticRegression", "full_data_model_fit"),
        ],
        "repair": True,
    },
    "pipeline_steps_leak.py": {
        "static": 2,
        "defects": [
            ("StandardScaler", "full_data_scaling"),
            ("LogisticRegression", "full_data_model_fit"),
        ],
        "repair": True,
    },
    "pipeline_selectk_leak.py": {
        "static": 3,
        "defects": [
            ("StandardScaler", "full_data_scaling"),
            ("SelectKBest", "full_data_feature_selection"),
            ("LogisticRegression", "full_data_model_fit"),
        ],
        "repair": True,
    },
    "pandas_scaler_leak.py": {
        "static": 1,
        "defects": [("StandardScaler", "full_data_scaling")],
        "repair": True,
    },
    "pandas_pipeline_leak.py": {
        "static": 2,
        "defects": [
            ("StandardScaler", "full_data_scaling"),
            ("LogisticRegression", "full_data_model_fit"),
        ],
        "repair": True,
    },
    "pipeline_clean.py": {"static": 0, "defects": [], "repair": False},
}


class TestRepoStyle(unittest.TestCase):
    def test_expected_outcomes(self):
        for name, exp in EXPECTED.items():
            with self.subTest(script=name):
                path = os.path.join(RS, name)
                scan = scan_script(path)
                self.assertEqual(len(scan.candidates), exp["static"])
                self.assertEqual(scan.uncovered, [])
                q = quantify_script(path, seeds=[0], attribution="none")
                got = [(d["operator"], d["family"]) for d in q["defects"]]
                self.assertEqual(sorted(got), sorted(exp["defects"]))
                self.assertTrue(all(d["confirmed"] for d in q["defects"]))
                # counterfactual clean equals a real replay of the clean script
                if name == "pipeline_clean.py":
                    r = run_script(path, seed=0, strict=True)
                    self.assertEqual(r.contaminated_events(), [])

    def test_repairs_are_verified(self):
        for name, exp in EXPECTED.items():
            if not exp["repair"]:
                continue
            with self.subTest(script=name):
                out = os.path.join(tempfile.mkdtemp(), "repaired.py")
                res = repair_script(os.path.join(RS, name), out=out, seeds=[0], verify=True)
                self.assertTrue(res["changed"])
                v = res["verification"]
                self.assertTrue(v["ran"])
                self.assertEqual(v["contaminated_events_after"], 0)
                self.assertEqual(v["residual_delta"], 0.0)
                self.assertTrue(v["verified"])

    def test_clean_pipeline_has_no_repair(self):
        res = repair_script(
            os.path.join(RS, "pipeline_clean.py"),
            out=os.path.join(tempfile.mkdtemp(), "x.py"),
            seeds=[0],
            verify=False,
        )
        self.assertFalse(res["changed"])


if __name__ == "__main__":
    unittest.main()
