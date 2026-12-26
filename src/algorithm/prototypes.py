"""Class-aware K-means prototypes learned before resampling."""

import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_X_y, check_is_fitted


class ClassAwarePrototypes(BaseEstimator):
    def __init__(self, n_prototypes=2, random_state=42, n_init=10):
        self.n_prototypes = n_prototypes
        self.random_state = random_state
        self.n_init = n_init

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        labels = np.unique(y)
        if not np.array_equal(labels, [0, 1]):
            raise ValueError("Prototype construction requires labels already mapped to 0 and 1.")
        centers, center_labels = [], []
        self.class_counts_ = {}
        for label in (0, 1):
            subset = X[y == label]
            self.class_counts_[label] = len(subset)
            count = min(int(self.n_prototypes), len(subset))
            if count < self.n_prototypes:
                warnings.warn(f"Class {label} has few samples; prototype count reduced from {self.n_prototypes} to {count}.")
            if count == 1:
                # Exact minimizer of the k-means within-class sum-of-squares objective for q=1
                class_centers = subset.mean(axis=0, keepdims=True)
            else:
                class_centers = KMeans(
                    n_clusters=count, random_state=self.random_state, n_init=self.n_init
                ).fit(subset).cluster_centers_
                # K-means cluster labels are arbitrary; lexicographic ordering makes names stable.
                order = np.lexsort(class_centers[:, ::-1].T)
                class_centers = class_centers[order]
            centers.extend(class_centers)
            center_labels.extend([label] * count)
        self.prototypes_ = np.asarray(centers, dtype=float)
        self.prototype_labels_ = np.asarray(center_labels, dtype=int)
        self.n_features_in_ = X.shape[1]
        return self

    def get_prototypes(self):
        check_is_fitted(self, "prototypes_")
        return self.prototypes_.copy(), self.prototype_labels_.copy()
