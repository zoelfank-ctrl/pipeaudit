import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from pipeaudit.frontend import scan_script


class TestFrontend(unittest.TestCase):
    def test_highdim_leak_candidate_and_edits(self):
        res = scan_script(os.path.join(EX, "highdim_leak.py"))
        self.assertEqual(res.split_style, "index")
        self.assertEqual(len(res.uncovered), 0)
        self.assertEqual(len(res.candidates), 1)
        c = res.candidates[0]
        self.assertEqual(c.operator, "SelectKBest")
        self.assertEqual(c.family, "full_data_feature_selection")
        self.assertEqual(c.severity, "high")
        self.assertTrue(c.repairable)
        repl = [e["replacement"] for e in c.edits]
        self.assertEqual(repl, ["X[tr]", "y[tr]"])

    def test_clean_has_no_candidate(self):
        res = scan_script(os.path.join(EX, "highdim_clean.py"))
        self.assertEqual(res.candidates, [])
        self.assertEqual(res.uncovered, [])

    def test_scaler_candidate(self):
        res = scan_script(os.path.join(EX, "scaler_leak.py"))
        self.assertEqual(len(res.candidates), 1)
        c = res.candidates[0]
        self.assertEqual(c.operator, "StandardScaler")
        self.assertEqual(c.family, "full_data_scaling")
        self.assertTrue(c.repairable)
        self.assertEqual([e["replacement"] for e in c.edits], ["X[tr]"])

    def test_duplicate_candidates_not_repairable(self):
        res = scan_script(os.path.join(EX, "duplicate_leak.py"))
        fams = {c.operator: c.family for c in res.candidates}
        self.assertEqual(fams.get("SelectKBest"), "duplicate_rows")
        self.assertEqual(fams.get("LogisticRegression"), "duplicate_rows")
        self.assertTrue(all(not c.repairable for c in res.candidates))

    def test_train_test_split_array_style_edits(self):
        src = (
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.feature_selection import SelectKBest\n"
            "X, y = load_my_data()\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)\n"
            "scaler = StandardScaler().fit(X)\n"
            "sel = SelectKBest(k=5).fit(X, y)\n"
        )
        d = tempfile.mkdtemp()
        p = os.path.join(d, "s.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        res = scan_script(p)
        self.assertEqual(res.split_style, "arrays")
        by_op = {c.operator: c for c in res.candidates}
        self.assertIn("StandardScaler", by_op)
        self.assertEqual([e["replacement"] for e in by_op["StandardScaler"].edits], ["X_train"])
        self.assertIn("SelectKBest", by_op)
        self.assertEqual([e["replacement"] for e in by_op["SelectKBest"].edits], ["X_train", "y_train"])

    def test_uncovered_operator_is_reported(self):
        src = (
            "class WeirdScaler:\n"
            "    def fit(self, X, y=None):\n"
            "        return self\n"
            "X, y = make_data()\n"
            "tr, te = split(y, 0)\n"
            "w = WeirdScaler().fit(X)\n"
        )
        d = tempfile.mkdtemp()
        p = os.path.join(d, "u.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        res = scan_script(p)
        self.assertEqual(res.candidates, [])
        ops = {u["operator"] for u in res.uncovered}
        self.assertIn("WeirdScaler", ops)

    def test_trained_model_on_train_rows_is_not_flagged(self):
        res = scan_script(os.path.join(EX, "highdim_clean.py"))
        # only fit calls that consume non-training rows are reported
        self.assertFalse(any(c.operator == "LogisticRegression" for c in res.candidates))


if __name__ == "__main__":
    unittest.main()
