"""Minimal runnable example for HS-MDGFE on an imbalanced binary task."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.algorithm.pipeline import HSMDGFEClassifier  # noqa: E402


def gmean_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tpr = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    tnr = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    return float(np.sqrt(tpr * tnr))


def main() -> None:
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_clusters_per_class=2,
        weights=[0.85, 0.15],
        flip_y=0.02,
        random_state=42,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        clf = HSMDGFEClassifier(
            classifier="logistic_regression",
            selected_raw_features=6,
            prototype_count_per_class=2,
            majority_ratio=2.0,
            smote_k_neighbors=5,
            granular_top_k=50,
            random_state=42 + fold,
        )
        clf.fit(X[tr], y[tr])
        y_pred = clf.predict(X[te])
        y_prob = clf.predict_proba(X[te])[:, 1]
        scores.append((
            roc_auc_score(y[te], y_prob),
            gmean_score(y[te], y_pred),
            f1_score(y[te], y_pred),
            accuracy_score(y[te], y_pred),
        ))

    mean_auc, mean_gmean, mean_f1, mean_acc = np.mean(scores, axis=0)
    print(f"5-fold CV (HS-MDGFE + LogisticRegression)")
    print(f"  AUC:      {mean_auc:.4f}")
    print(f"  G-Mean:   {mean_gmean:.4f}")
    print(f"  F1:       {mean_f1:.4f}")
    print(f"  Accuracy: {mean_acc:.4f}")


if __name__ == "__main__":
    main()
