"""Duplicated evaluation rows in training (pre-split oversampling without replacement
of test rows).

A fraction (`PIPE_AUDIT_DUP_FRAC`, default 0.5) of the test rows is copied into the
training set before fitting.  Both the selector and the classifier then see
duplicates of the rows they are evaluated on.  The row set is a concatenation,
so the static repair has no slice to rewrite: the defect is confirmed and
quantified at runtime, and fixing it needs a manual change (move resampling
behind the split / drop duplicated rows).
"""
import os

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
DUP_FRAC = float(os.environ.get("PIPE_AUDIT_DUP_FRAC", "0.5"))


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

# LEAK: copy a fraction of the evaluation rows into the training set
rng = np.random.RandomState(SEED + 7)
n_dup = int(round(len(te) * DUP_FRAC))
pick = rng.choice(len(te), size=n_dup, replace=False)
X_train = np.vstack([X[tr], X[te][pick]])
y_train = np.concatenate([y[tr], y[te[pick]]])

selector = SelectKBest(f_classif, k=5).fit(X_train, y_train)
clf = LogisticRegression(max_iter=3000, random_state=0).fit(selector.transform(X_train), y_train)
proba = clf.predict_proba(selector.transform(X[te]))[:, 1]
auc = roc_auc_score(y[te], proba)

if __name__ == "__main__":
    print(f"seed={SEED} dup_frac={DUP_FRAC} roc_auc={auc:.4f}")
