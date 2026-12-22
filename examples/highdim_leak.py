"""High-dimensional example: a feature selector fitted on all rows.

n=120, p=400, 8 informative features, 10% label noise; 70/30 stratified split
(84 train / 36 test).  SelectKBest is fitted on X, y (all rows, including the
test rows) before the logistic regression is trained on the training rows.

Run standalone:      python examples/highdim_leak.py
Audit:               python -m pipeaudit scan examples/highdim_leak.py
Quantify (seeds):    python -m pipeaudit quantify examples/highdim_leak.py --metric roc_auc --seeds 0-9
Repair and verify:   python -m pipeaudit repair examples/highdim_leak.py --out repaired.py
"""
import os

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))


def make_data(seed):
    X, y = make_classification(
        n_samples=120,
        n_features=400,
        n_informative=8,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=0.6,
        flip_y=0.10,
        weights=[0.5, 0.5],
        random_state=seed,
    )
    return X.astype(float), y


def split(y, seed, test_size=0.3):
    """Stratified train/test split returning row indices."""
    rng = np.random.RandomState(seed + 100)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = max(1, int(round(len(idx) * test_size)))
        te.extend(idx[:n_te])
        tr.extend(idx[n_te:])
    return np.array(tr), np.array(te)


X, y = make_data(SEED)
tr, te = split(y, SEED)

# LEAK: the selector reads y of all rows (including test rows) when fitted
selector = SelectKBest(f_classif, k=5).fit(X, y)
X_selected = selector.transform(X)

clf = LogisticRegression(max_iter=3000, random_state=0).fit(X_selected[tr], y[tr])
proba = clf.predict_proba(X_selected[te])[:, 1]
auc = roc_auc_score(y[te], proba)

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={auc:.4f}")
