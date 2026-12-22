"""Repo-style idiom: pandas DataFrame + ``train_test_split`` (DataFrames returned)
+ ``StandardScaler().fit(X)`` on the full frame before the split is used.

The frame is untagged (it does not come from a patched loader): the ledger
falls back to content hashes of the rows and carries them through ``transform``
so that the fit on the raw frame can still be matched with the transformed
evaluation rows.

Expected audit:
  scan     1 confirmed defect (StandardScaler, hit mode = hash), repairable
  repair   fit(X) -> fit(X_train) -> verified
"""
import os

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("PIPE_AUDIT_SEED", "0"))
data = load_breast_cancer(as_frame=True)
df = data.frame
X = df.drop(columns="target")
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=SEED, stratify=y
)

# LEAK: scaler statistics are estimated on the full frame
scaler = StandardScaler().fit(X)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

clf = LogisticRegression(max_iter=2000, random_state=0).fit(X_train_s, y_train)
proba = clf.predict_proba(X_test_s)
score = roc_auc_score(y_test, proba[:, 1])

if __name__ == "__main__":
    print(f"seed={SEED} roc_auc={score:.4f}")
