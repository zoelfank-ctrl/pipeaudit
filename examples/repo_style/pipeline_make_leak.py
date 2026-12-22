"""Repo-style idiom: scikit-learn tutorial with ``train_test_split`` +
``make_pipeline(StandardScaler, LogisticRegression)`` fitted on all rows.

This is the shape of most "quick start" scripts in public repositories: the
split is created early and correct, but the pipeline is then fitted on the
whole data set before being scored on the test rows.

Expected audit:
  scan     2 confirmed defects (StandardScaler, LogisticRegression) at one line
  quantify counterfactual Delta for both operators (both are repairable)
  repair   pipeline.fit(X_train, y_train) -> verified (residual 0)
"""
import os

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
data = load_breast_cancer()
X, y = data.data.astype(float), data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

pipeline = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2000, random_state=0)
)
# LEAK: the whole pipeline (scaler + classifier) is fitted on every row
pipeline.fit(X, y)

proba = pipeline.predict_proba(X_test)
score = roc_auc_score(y_test, proba[:, 1])

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={score:.4f}")
