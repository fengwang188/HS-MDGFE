"""Mutual-information selection applied only to granular candidates."""

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from .fast_mutual_info import mutual_info_classif_continuous_exact


class GranularMISelector(BaseEstimator, TransformerMixin):
    def __init__(self, n_features=50, random_state=42, n_neighbors=3, redundancy_lambda=0.0):
        self.n_features = n_features
        self.random_state = random_state
        self.n_neighbors = n_neighbors
        self.redundancy_lambda = redundancy_lambda

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        scores = mutual_info_classif_continuous_exact(
            X,
            y,
            random_state=self.random_state,
            n_neighbors=self.n_neighbors,
        )
        # lambda=0 is deliberately the original stable MI ordering bit for bit.
        if float(self.redundancy_lambda) == 0.0:
            order = np.argsort(-scores, kind="stable")
            self.selected_indices_ = order[: min(int(self.n_features), X.shape[1])]
            self.redundancy_penalized_count_ = 0
        else:
            # Spearman correlation is rank-Pearson correlation.  NaNs from
            # constant columns are treated as zero redundancy deterministically.
            ranks = np.apply_along_axis(rankdata, 0, X, method="average")
            corr = np.abs(np.corrcoef(ranks, rowvar=False)); corr = np.nan_to_num(corr, nan=0.0); np.fill_diagonal(corr, 0.0)
            selected=[]; remaining=list(range(X.shape[1])); penalized=0
            while remaining and len(selected) < min(int(self.n_features), X.shape[1]):
                redundancy=np.array([corr[i,selected].max() if selected else 0.0 for i in remaining])
                values=scores[remaining]-float(self.redundancy_lambda)*redundancy
                # stable argmax preserves original feature order for exact ties.
                choice=int(np.argmax(values)); penalized += int(redundancy[choice] > 0)
                selected.append(remaining.pop(choice))
            self.selected_indices_=np.asarray(selected,dtype=int)
            self.redundancy_penalized_count_=penalized
        self.scores_ = scores
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_indices_")
        return check_array(X, dtype=float)[:, self.selected_indices_]

    def get_support(self, indices=False):
        check_is_fitted(self, "selected_indices_")
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask
