import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
EX = os.path.join(ROOT, "examples")

from pipeaudit.ledger import (
    METRIC_NOT_FOUND,
    ScriptRunError,
    TrackedArray,
    _as_tracked,
    run_script,
)


class TestLedger(unittest.TestCase):
    def test_highdim_leak_confirmed(self):
        r = run_script(os.path.join(EX, "highdim_leak.py"), seed=0, metric="roc_auc", strict=True)
        self.assertEqual(r.metric_name, "roc_auc")
        self.assertAlmostEqual(r.metric_value, 0.7870, places=3)
        bad = r.contaminated_events()
        self.assertEqual(len(bad), 1)
        ev = bad[0]
        self.assertEqual(ev.operator, "SelectKBest")
        self.assertEqual(ev.n_rows, 120)
        self.assertEqual(ev.eval_rows_touched, 36)
        self.assertEqual(ev.hit_mode, "id")
        # the classifier is fitted on training rows only
        clf = [e for e in r.events if e.operator == "LogisticRegression"]
        self.assertEqual(len(clf), 1)
        self.assertFalse(clf[0].contaminated)

    def test_clean_script_has_no_contamination(self):
        r = run_script(os.path.join(EX, "highdim_clean.py"), seed=0, metric="roc_auc", strict=True)
        self.assertEqual(r.contaminated_events(), [])
        self.assertAlmostEqual(r.metric_value, 0.6358, places=3)

    def test_scaler_leak_confirmed(self):
        r = run_script(os.path.join(EX, "scaler_leak.py"), seed=0, strict=True)
        bad = r.contaminated_events()
        self.assertEqual([e.operator for e in bad], ["StandardScaler"])
        self.assertEqual(bad[0].n_rows, 569)
        self.assertEqual(bad[0].eval_rows_touched, 171)

    def test_duplicate_leak_confirmed_by_ids(self):
        r = run_script(os.path.join(EX, "duplicate_leak.py"), seed=0, strict=True)
        bad = r.contaminated_events()
        self.assertEqual({e.operator for e in bad}, {"SelectKBest", "LogisticRegression"})
        for e in bad:
            self.assertEqual(e.n_rows, 102)
            self.assertEqual(e.eval_rows_touched, 18)
            self.assertEqual(e.hit_mode, "id")

    def test_seed_changes_metric(self):
        a = run_script(os.path.join(EX, "highdim_leak.py"), seed=0, strict=True)
        b = run_script(os.path.join(EX, "highdim_leak.py"), seed=1, strict=True)
        self.assertNotAlmostEqual(a.metric_value, b.metric_value, places=4)

    def test_metric_not_found(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "nometric.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("print('hello')\n")
        r = run_script(p, seed=0, strict=False)
        self.assertEqual(r.error_kind, METRIC_NOT_FOUND)
        with self.assertRaises(ScriptRunError):
            run_script(p, seed=0, strict=True)

    def test_runtime_error_captured(self):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "boom.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write("raise ValueError('boom')\n")
        r = run_script(p, seed=0, strict=False)
        self.assertEqual(r.error_kind, "runtime_error")
        self.assertIn("ValueError", r.error)

    def test_tracked_array_slicing(self):
        base = np.arange(20).reshape(10, 2)
        arr = _as_tracked(base, np.arange(10))
        self.assertIsInstance(arr, TrackedArray)
        self.assertEqual(list(arr._row_ids), list(range(10)))
        sub = arr[[2, 5, 7]]
        self.assertEqual(list(sub._row_ids), [2, 5, 7])
        mask = np.array([True, False] * 5)
        self.assertEqual(list(arr[mask]._row_ids), [0, 2, 4, 6, 8])
        # column slicing keeps row ids
        self.assertEqual(list(arr[:, 0]._row_ids), list(range(10)))
        # arithmetic loses tags safely (or keeps them, but never crashes)
        _ = arr * 2.0
        # numpy internals call arr[()] (0-d view) and sort with axis=0; neither may crash
        self.assertEqual(np.shape(arr[()]), (10, 2))
        _ = np.sort(arr, axis=0)
        _ = np.allclose(np.ones((2, 2)), np.ones((2, 2)))

    # -- evaluation-set provenance ---------------------------------------
    _SCORE_SCRIPT = """\
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = make_classification(n_samples=300, n_features=8, n_informative=5, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
clf = LogisticRegression(max_iter=500).fit(X_train, y_train)
train_score = clf.score(X_train, y_train)
test_score = clf.score(X_test, y_test)
print(accuracy_score(y_test, clf.predict(X_test)), train_score, test_score)
"""

    def test_insample_score_is_not_an_evaluation_set(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "score_script.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(self._SCORE_SCRIPT)
            r = run_script(p, seed=0, metric="accuracy", strict=False)
        self.assertIsNone(r.error_kind)
        lr = [e for e in r.events if e.operator == "LogisticRegression"]
        self.assertEqual(len(lr), 1)
        self.assertEqual(lr[0].n_rows, 210)
        # the in-sample score(X_train, y_train) was recorded but is not an eval set
        self.assertGreaterEqual(len(r.insample_calls), 1)
        self.assertEqual(lr[0].contaminated, False)
        # only the rows passed to score(X_test)/predict(X_test) define the eval set
        self.assertEqual(len(r.eval_ids), 90)

    _GRID_SCRIPT = """\
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.svm import SVC

X, y = make_classification(n_samples=240, n_features=6, n_informative=4, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
search = GridSearchCV(SVC(), {"C": [0.5, 1.0]}, cv=3).fit(X_train, y_train)
acc = (search.predict(X_test) == y_test).mean()
print(acc)
"""

    def test_gridsearch_inner_folds_are_not_evaluation_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "grid_script.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(self._GRID_SCRIPT)
            r = run_script(p, seed=0, metric="accuracy", strict=False)
        self.assertIsNone(r.error_kind)
        self.assertGreaterEqual(len(r.events), 6)  # 2 settings x 3 folds + refit
        self.assertEqual([e for e in r.events if e.contaminated], [])
        # only the outer predict on X_test defines the evaluation set
        self.assertLessEqual(len(r.eval_ids), 60)

    _FOREST_CV_SCRIPT = """\
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score

X, y = make_classification(n_samples=400, n_features=8, n_informative=5, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
clf = RandomForestClassifier(n_estimators=20, n_jobs=2, random_state=0)
cv_auc = cross_val_score(clf, X_train, y_train, cv=StratifiedKFold(3), scoring="roc_auc").mean()
clf.fit(X_train, y_train)
test_auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
print(test_auc, cv_auc)
"""

    def test_forest_cv_and_worker_threads_are_not_evaluation_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "forest_cv.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(self._FOREST_CV_SCRIPT)
            r = run_script(p, seed=0, metric="roc_auc", strict=False)
        self.assertIsNone(r.error_kind)
        self.assertEqual([e for e in r.events if e.contaminated], [])
        # only X_test (100 rows) is the held-out evaluation set
        self.assertEqual(len(r.eval_ids), 100)
        self.assertEqual(len(r.eval_hashes), 0)

    def test_install_hooks_handles_iterative_imputer(self):
        from pipeaudit import ledger

        ledger.install_hooks()
        self.assertTrue(ledger._HOOKS_INSTALLED)


if __name__ == "__main__":
    unittest.main()
