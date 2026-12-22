"""Repo-style idiom: three-step pipeline (scaler, univariate selector, classifier)
fitted on the full data set after ``train_test_split``.

Expected audit:
  scan     3 confirmed defects at the ``pipeline.fit`` line:
           StandardScaler (full_data_scaling), SelectKBest (full_data_feature_selection),
           LogisticRegression (full_data_model_fit)
  quantify per-operator Delta and total inflation
  repair   pipeline.fit(X_train, y_train) -> verified
"""
import os

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
X, y = make_classification(
    n_samples=180,
    n_features=40,
    n_informative=8,
    n_redundant=0,
    n_classes=2,
    weights=[0.5, 0.5],
    class_sep=0.7,
    flip_y=0.08,
    random_state=SEED,
)
X = X.astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

pipeline = make_pipeline(
    StandardScaler(),
    SelectKBest(f_classif, k=10),
    LogisticRegression(max_iter=2000, random_state=0),
)
# LEAK: every step is fitted on all rows (y is passed to the selector as well)
pipeline.fit(X, y)

proba = pipeline.predict_proba(X_test)
score = roc_auc_score(y_test, proba[:, 1])

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={score:.4f}")
