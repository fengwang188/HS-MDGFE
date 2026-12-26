"""Deterministic MID-style mRMR feature selection."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .fast_mutual_info import (
    ContinuousMIWorkspace,
    mutual_info_classif_continuous_exact,
)


class MRMRSelector(BaseEstimator, TransformerMixin):
    """Select features using relevance minus mean redundancy (MID)."""

    def __init__(self, n_features=6, random_state=42, n_neighbors=3):
        self.n_features = n_features
        self.random_state = random_state
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        target = min(int(self.n_features), X.shape[1])
        if target < 1:
            raise ValueError("mRMR must select at least one feature.")
        relevance = mutual_info_classif_continuous_exact(
            X,
            y,
            random_state=self.random_state,
            n_neighbors=self.n_neighbors,
        )
        self._redundancy_workspace_ = ContinuousMIWorkspace.from_matrix(
            X,
            random_state=self.random_state,
            n_neighbors=self.n_neighbors,
        )
        selected = [int(np.argmax(relevance))]
        cache = {}
        history = [{"step": 1, "feature": selected[0], "score": float(relevance[selected[0]])}]
        while len(selected) < target:
            scores = np.full(X.shape[1], -np.inf)
            for candidate in range(X.shape[1]):
                if candidate in selected:
                    continue
                redundancies = [self._redundancy(X, candidate, old, cache) for old in selected]
                scores[candidate] = relevance[candidate] - float(np.mean(redundancies))
            chosen = int(np.argmax(scores))  # np.argmax gives stable lower-index tie breaking.
            selected.append(chosen)
            history.append({"step": len(selected), "feature": chosen, "score": float(scores[chosen])})
        self.selected_indices_ = np.asarray(selected, dtype=int)
        self.relevance_ = relevance
        self.history_ = history
        self.n_features_in_ = X.shape[1]
        return self

    def _redundancy(self, X, left, right, cache):
        key = tuple(sorted((left, right)))
        if key not in cache:
            # The workspace reproduces the two one-column regression calls
            # bit-for-bit while avoiding repeated validation/scaling/noise setup.
            cache[key] = self._redundancy_workspace_.symmetric(left, right)
        return cache[key]

    def transform(self, X):
        check_is_fitted(self, "selected_indices_")
        X = check_array(X, dtype=float)
        return X[:, self.selected_indices_]

    def get_support(self, indices=False):
        check_is_fitted(self, "selected_indices_")
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask
