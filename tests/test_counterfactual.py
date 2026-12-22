import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from pipeaudit.counterfactual import parse_seeds, quantify_script


class TestCounterfactual(unittest.TestCase):
    def test_parse_seeds(self):
        self.assertEqual(parse_seeds("0-9"), list(range(10)))
        self.assertEqual(parse_seeds("0,2,4"), [0, 2, 4])
        self.assertEqual(parse_seeds("1-2,7"), [1, 2, 7])
        self.assertEqual(parse_seeds(3), [3])
        with self.assertRaises(ValueError):
            parse_seeds("")

    def test_highdim_magnitude(self):
        rep = quantify_script(
            os.path.join(EX, "highdim_leak.py"), metric="roc_auc", seeds=[0, 1], attribution="sequential"
        )
        self.assertEqual(rep["metric"], "roc_auc")
        self.assertEqual(len(rep["defects"]), 1)
        d = rep["defects"][0]
        self.assertEqual(d["operator"], "SelectKBest")
        self.assertEqual(d["n_eval_rows_touched"], 36)
        self.assertTrue(d["auto_repair_available"])
        self.assertEqual(d["source"], "runtime+static")
        # Delta equals baseline - clean, by construction
        delta = d["counterfactual_delta"]["mean"]
        base = rep["baseline"]["mean"]
        clean = rep["clean_all_fixed"]["mean"]
        self.assertGreater(delta, 0.02)
        self.assertAlmostEqual(delta, base - clean, places=5)
        self.assertAlmostEqual(rep["inflation_total"]["mean"], delta, places=5)
        # sequential attribution of a single defect equals its Delta
        seq = rep["attribution"]["sequential"]
        self.assertEqual(len(seq), 1)
        self.assertAlmostEqual(seq[0]["delta"]["mean"], delta, places=5)

    def test_clean_report(self):
        rep = quantify_script(os.path.join(EX, "highdim_clean.py"), seeds=[0], attribution="none")
        self.assertEqual(rep["defects"], [])
        self.assertEqual(rep["inflation_total"]["mean"], 0.0)
        self.assertAlmostEqual(rep["baseline"]["mean"], rep["clean_all_fixed"]["mean"], places=9)

    def test_duplicate_attribution_sums(self):
        rep = quantify_script(
            os.path.join(EX, "duplicate_leak.py"), seeds=[0], attribution="both"
        )
        self.assertEqual(len(rep["defects"]), 2)
        total = rep["inflation_total"]["mean"]
        seq_sum = sum(a["delta"]["mean"] for a in rep["attribution"]["sequential"])
        self.assertAlmostEqual(seq_sum, total, places=5)
        shap = rep["attribution"]["shapley"]
        self.assertEqual(len(shap), 2)
        self.assertAlmostEqual(sum(a["value"] for a in shap), total, places=5)
        self.assertTrue(all(a["value"] > 0 for a in shap))

    def test_scaler_leak_small_magnitude(self):
        rep = quantify_script(os.path.join(EX, "scaler_leak.py"), seeds=[0], attribution="none")
        self.assertEqual(len(rep["defects"]), 1)
        d = rep["defects"][0]
        self.assertEqual(d["family"], "full_data_scaling")
        self.assertEqual(d["n_eval_rows_touched"], 171)
        self.assertLess(abs(d["counterfactual_delta"]["mean"]), 0.01)

    def test_unconfirmed_static_candidates_listed(self):
        # when the script is not executed, static candidates are not confirmed;
        # quantify executes, so here we only check that clean has none.
        rep = quantify_script(os.path.join(EX, "highdim_clean.py"), seeds=[0], attribution="none")
        self.assertEqual(rep["unconfirmed_static_candidates"], [])


if __name__ == "__main__":
    unittest.main()
