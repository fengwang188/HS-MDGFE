"""End-to-end unit tests for HSMDGFEClassifier."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification

from src.algorithm.pipeline import HSMDGFEClassifier


def test_hs_mdgfe_fit_predict_and_proba():
    X, y = make_classification(
        n_samples=180,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.8, 0.2],
        random_state=42,
    )
    X_tr, y_tr = X[:140], y[:140]
    X_te = X[140:]

    clf = HSMDGFEClassifier(
        classifier="logistic_regression",
        selected_raw_features=5,
        prototype_count_per_class=2,
        majority_ratio=2.0,
        smote_k_neighbors=5,
        granular_top_k=20,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    preds = clf.predict(X_te)
    probs = clf.predict_proba(X_te)

    assert preds.shape == (len(X_te),)
    assert set(np.unique(preds)).issubset({0, 1})
    assert probs.shape == (len(X_te), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(np.isfinite(probs))


def test_hs_mdgfe_reproducible_with_same_seed():
    X, y = make_classification(
        n_samples=160,
        n_features=7,
        n_informative=4,
        weights=[0.8, 0.2],
        random_state=7,
    )
    clf1 = HSMDGFEClassifier(classifier="rbf_svm", granular_top_k=15, random_state=11).fit(X[:120], y[:120])
    clf2 = HSMDGFEClassifier(classifier="rbf_svm", granular_top_k=15, random_state=11).fit(X[:120], y[:120])

    assert np.allclose(clf1.predict_proba(X[120:]), clf2.predict_proba(X[120:]))
