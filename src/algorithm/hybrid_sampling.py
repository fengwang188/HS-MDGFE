"""RUS-SMOTE with retained-row provenance and explicit edge handling."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from .exceptions import InsufficientMinorityError
from .types import SamplingResult


class HybridRUSSMOTE:
    def __init__(self, majority_ratio=3.0, k_neighbors=5, random_state=42):
        self.majority_ratio = majority_ratio
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        counts = dict(zip(*np.unique(y, return_counts=True), strict=True))
        if set(counts) != {0, 1}:
            raise ValueError("RUS-SMOTE requires both classes to be present with labels 0/1.")
        minority_label = min(counts, key=counts.get)
        majority_label = 1 - minority_label
        if counts[minority_label] < 2:
            raise InsufficientMinorityError("Fewer than two minority samples; SMOTE cannot safely synthesize new samples.")
        rng = np.random.default_rng(self.random_state)
        minority_idx = np.flatnonzero(y == minority_label)
        majority_idx = np.flatnonzero(y == majority_label)
        target_majority = min(len(majority_idx), int(np.ceil(self.majority_ratio * len(minority_idx))))
        kept_majority = np.sort(rng.choice(majority_idx, target_majority, replace=False))
        retained = np.sort(np.concatenate([minority_idx, kept_majority]))
        X_rus, y_rus = X[retained], y[retained]
        post_counts = dict(zip(*np.unique(y_rus, return_counts=True), strict=True))
        if post_counts[minority_label] < post_counts[majority_label]:
            effective_k = min(int(self.k_neighbors), post_counts[minority_label] - 1)
            smote = SMOTE(k_neighbors=effective_k, random_state=self.random_state)
            X_final, y_final = smote.fit_resample(X_rus, y_rus)
        else:
            effective_k = None
            X_final, y_final = X_rus.copy(), y_rus.copy()
        synthetic_count = len(X_final) - len(X_rus)
        provenance = pd.DataFrame({
            "row_kind": ["retained_original"] * len(X_rus) + ["smote_synthetic"] * synthetic_count,
            "source_index": retained.tolist() + [pd.NA] * synthetic_count,
        })
        self.statistics_ = {
            "before": counts,
            "after_rus": post_counts,
            "after_smote": dict(zip(*np.unique(y_final, return_counts=True), strict=True)),
            "retained_indices": retained.tolist(),
            "synthetic_count": synthetic_count,
            "effective_k_neighbors": effective_k,
        }
        return SamplingResult(X_final, y_final, provenance, self.statistics_.copy())
