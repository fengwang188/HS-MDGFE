"""Pairwise multi-distance granular feature expansion."""

from itertools import combinations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from .constants import METRIC_NAMES
from .granular_metrics import pairwise_relations


class GranularExpansion(BaseEstimator, TransformerMixin):
    def __init__(self, metrics=METRIC_NAMES):
        self.metrics = metrics

    def fit(self, X, y=None, prototypes=None, prototype_labels=None):
        X = check_array(X, dtype=float)
        if X.shape[1] < 2:
            raise ValueError("Granular expansion requires at least two selected raw features.")
        if prototypes is None:
            raise ValueError("Prototypes learned strictly from the training fold must be provided.")
        prototypes = check_array(prototypes, dtype=float)
        if prototypes.shape[1] != X.shape[1]:
            raise ValueError("Prototype dimensionality does not match the number of selected raw features.")
        self.prototypes_ = prototypes.copy()
        self.prototype_labels_ = np.asarray(prototype_labels, dtype=int).copy()
        self.pairs_ = list(combinations(range(X.shape[1]), 2))
        self.metrics_ = tuple(self.metrics)
        self.feature_names_out_ = [
            f"g_f{a}_f{b}_c{self.prototype_labels_[h]}_p{h}_{metric}"
            for a, b in self.pairs_
            for h in range(len(self.prototypes_))
            for metric in self.metrics_
        ]
        return self

    def transform(self, X):
        check_is_fitted(self, "prototypes_")
        X = check_array(X, dtype=float)
        blocks = []
        for a, b in self.pairs_:
            pair = X[:, [a, b]]
            for prototype in self.prototypes_:
                blocks.append(pairwise_relations(pair, prototype[[a, b]], self.metrics_))
        return np.column_stack(blocks)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)
