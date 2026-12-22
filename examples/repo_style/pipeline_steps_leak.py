"""Repo-style idiom: explicit ``Pipeline(steps=[("scaler", ...), ("clf", ...)])``
fitted on the full data set after a proper ``train_test_split``.

Expected audit:
  scan     2 confirmed defects at the ``pipeline.fit`` line, both repairable
  repair   pipeline.fit(X_train, y_train) -> verified
"""
import os

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
data = load_breast_cancer()
X, y = data.data.astype(float), data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=0)),
    ]
)
# LEAK: fitted on all rows
pipeline.fit(X, y)

proba = pipeline.predict_proba(X_test)
score = roc_auc_score(y_test, proba[:, 1])

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={score:.4f}")
