"""Benign-looking leak with (near) zero magnitude.

StandardScaler is fitted on the full breast-cancer data set before the split.
The ledger flags the defect, but scaling statistics estimated from 30% more rows
barely move a saturated classifier: quantification reports a Delta near zero.
This is the example that shows why a flag alone is not enough.
"""
import os

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))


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


data = load_breast_cancer()
X = data.data.astype(float)
y = data.target
tr, te = split(y, SEED)

# LEAK: scaler statistics are estimated from training + evaluation rows
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

selector = SelectKBest(f_classif, k=10).fit(Xs[tr], y[tr])
clf = LogisticRegression(max_iter=2000, random_state=0).fit(selector.transform(Xs[tr]), y[tr])
proba = clf.predict_proba(selector.transform(Xs[te]))[:, 1]
auc = roc_auc_score(y[te], proba)

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={auc:.6f}")
