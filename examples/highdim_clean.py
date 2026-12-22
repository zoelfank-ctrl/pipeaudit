"""Clean control: the same pipeline with the selector fitted on training rows only.

Expected audit result: zero confirmed defects.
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

selector = SelectKBest(f_classif, k=5).fit(X[tr], y[tr])
X_selected = selector.transform(X)

clf = LogisticRegression(max_iter=3000, random_state=0).fit(X_selected[tr], y[tr])
proba = clf.predict_proba(X_selected[te])[:, 1]
auc = roc_auc_score(y[te], proba)

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={auc:.4f}")
