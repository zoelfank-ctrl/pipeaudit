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


def _write(src: str) -> str:
    p = os.path.join(tempfile.mkdtemp(), "s.py")
    with open(p, "w", encoding="utf-8") as f:
        f.write(src)
    return p


class TestPipelineSupport(unittest.TestCase):
    def test_make_pipeline_static_candidates_and_edits(self):
        res = scan_script(os.path.join(RS, "pipeline_make_leak.py"))
        self.assertEqual(res.split_style, "arrays")
        self.assertEqual(res.uncovered, [])
        fams = {c.operator: c.family for c in res.candidates}
        self.assertEqual(
            fams,
            {
                "StandardScaler": "full_data_scaling",
                "LogisticRegression": "full_data_model_fit",
            },
        )
        for c in res.candidates:
            self.assertTrue(c.repairable)
            self.assertEqual([e["replacement"] for e in c.edits], ["X_train", "y_train"])
            self.assertEqual(c.line, 35)

    def test_steps_pipeline_static_candidates(self):
        res = scan_script(os.path.join(RS, "pipeline_steps_leak.py"))
        self.assertEqual(res.uncovered, [])
        self.assertEqual(
            sorted(c.operator for c in res.candidates),
            ["LogisticRegression", "StandardScaler"],
        )
        self.assertTrue(all(c.repairable for c in res.candidates))

    def test_pipeline_runtime_and_quantify(self):
        leak = os.path.join(RS, "pipeline_make_leak.py")
        clean = os.path.join(RS, "pipeline_clean.py")
        r = run_script(leak, seed=0, metric="roc_auc", strict=True)
        bad = r.contaminated_events()
        self.assertEqual({e.operator for e in bad}, {"StandardScaler", "LogisticRegression"})
        self.assertTrue(all(e.eval_rows_touched == 171 for e in bad))
        self.assertTrue(all(e.hit_mode == "id" for e in bad))
        rc = run_script(clean, seed=0, metric="roc_auc", strict=True)
        self.assertEqual(rc.contaminated_events(), [])
        q = quantify_script(leak, seeds=[0], attribution="none")
        self.assertEqual(len(q["defects"]), 2)
        self.assertEqual(
            {d["family"] for d in q["defects"]},
            {"full_data_scaling", "full_data_model_fit"},
        )
        self.assertTrue(all(d["auto_repair_available"] for d in q["defects"]))
        self.assertEqual(round(rc.metric_value, 6), q["clean_all_fixed"]["mean"])

    def test_pipeline_repair_verified(self):
        out = os.path.join(tempfile.mkdtemp(), "rep.py")
        res = repair_script(
            os.path.join(RS, "pipeline_make_leak.py"), out=out, seeds=[0], verify=True
        )
        self.assertTrue(res["changed"])
        self.assertIn("pipeline.fit(X_train, y_train)", res["diff"])
        self.assertTrue(res["verification"]["verified"])
        self.assertEqual(res["verification"]["contaminated_events_after"], 0)

    def test_pandas_frame_hash_mode_and_repair(self):
        leak = os.path.join(RS, "pandas_scaler_leak.py")
        res = scan_script(leak)
        self.assertEqual([(c.operator, c.family) for c in res.candidates],
                         [("StandardScaler", "full_data_scaling")])
        r = run_script(leak, seed=0, metric="roc_auc", strict=True)
        bad = r.contaminated_events()
        self.assertEqual([e.operator for e in bad], ["StandardScaler"])
        self.assertEqual(bad[0].hit_mode, "hash")
        self.assertEqual(bad[0].eval_rows_touched, 171)
        q = quantify_script(leak, seeds=[0], attribution="none")
        self.assertEqual(len(q["defects"]), 1)
        out = os.path.join(tempfile.mkdtemp(), "rep.py")
        rep = repair_script(leak, out=out, seeds=[0], verify=True)
        self.assertTrue(rep["changed"])
        self.assertIn("StandardScaler().fit(X_train)", rep["diff"])
        self.assertTrue(rep["verification"]["verified"])

    def test_pandas_frame_pipeline_verified(self):
        leak = os.path.join(RS, "pandas_pipeline_leak.py")
        q = quantify_script(leak, seeds=[0], attribution="none")
        self.assertEqual(
            sorted(d["operator"] for d in q["defects"]),
            ["LogisticRegression", "StandardScaler"],
        )
        out = os.path.join(tempfile.mkdtemp(), "rep.py")
        rep = repair_script(leak, out=out, seeds=[0], verify=True)
        self.assertTrue(rep["changed"])
        self.assertTrue(rep["verification"]["verified"])


class TestDuplicateSplitAndDecomposition(unittest.TestCase):
    def test_replicate_before_split_is_duplicate_rows(self):
        src = (
            "import numpy as np\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "X, y = load_data()\n"
            "extra = np.arange(10)\n"
            "X = np.concatenate([X, X[extra]])\n"
            "y = np.concatenate([y, y[extra]])\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)\n"
            "scaler = StandardScaler().fit(X_train)\n"
            "X_train_s = scaler.transform(X_train)\n"
            "clf = LogisticRegression().fit(X_train_s, y_train)\n"
        )
        res = scan_script(_write(src))
        by_op = {c.operator: c for c in res.candidates}
        self.assertEqual(by_op["StandardScaler"].family, "duplicate_rows")
        self.assertEqual(by_op["LogisticRegression"].family, "duplicate_rows")
        self.assertFalse(any(c.repairable for c in res.candidates))

    def test_oversampling_training_rows_after_split_is_not_flagged(self):
        src = (
            "import numpy as np\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "X, y = load_data()\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)\n"
            "extra = np.arange(10)\n"
            "X_train = np.concatenate([X_train, X_train[extra]])\n"
            "y_train = np.concatenate([y_train, y_train[extra]])\n"
            "scaler = StandardScaler().fit(X_train)\n"
            "clf = LogisticRegression().fit(scaler.transform(X_train), y_train)\n"
        )
        res = scan_script(_write(src))
        self.assertEqual(res.candidates, [])

    def test_pca_is_registered_and_repairable(self):
        src = (
            "import numpy as np\n"
            "from sklearn.decomposition import PCA\n"
            "from sklearn.model_selection import train_test_split\n"
            "X, y = load_data()\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)\n"
            "pca = PCA(n_components=3).fit(X)\n"
        )
        res = scan_script(_write(src))
        self.assertEqual([(c.operator, c.family) for c in res.candidates],
                         [("PCA", "full_data_decomposition")])
        self.assertTrue(res.candidates[0].repairable)
        self.assertEqual([e["replacement"] for e in res.candidates[0].edits], ["X_train"])

    def test_pipeline_with_unregistered_step_is_uncovered(self):
        src = (
            "from sklearn.pipeline import make_pipeline\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "X, y = load_data()\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)\n"
            "pipe = make_pipeline(StandardScaler(), MysteryModel())\n"
            "pipe.fit(X, y)\n"
        )
        res = scan_script(_write(src))
        ops = {u["operator"] for u in res.uncovered}
        self.assertIn("MysteryModel", ops)
        self.assertIn("StandardScaler", {c.operator for c in res.candidates})


if __name__ == "__main__":
    unittest.main()
