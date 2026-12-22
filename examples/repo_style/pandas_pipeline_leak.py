"""Repo-style idiom: pandas DataFrame fed to a ``make_pipeline`` that is fitted on
the whole frame after ``train_test_split``.

Both steps of the pipeline are reported at the ``pipeline.fit`` line; the rows
are matched by propagated content hashes because DataFrames are untagged.

Expected audit:
  scan     2 confirmed defects (StandardScaler, LogisticRegression), repairable
  repair   pipeline.fit(X, y) -> pipeline.fit(X_train, y_train) -> verified
"""
import os

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
data = load_breast_cancer(as_frame=True)
df = data.frame
X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

pipeline = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2000, random_state=0)
)
# LEAK: pipeline fitted on the full frame
pipeline.fit(X, y)

proba = pipeline.predict_proba(X_test)
score = roc_auc_score(y_test, proba[:, 1])

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={score:.4f}")
