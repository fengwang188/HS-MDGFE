"""Bit-exact fast mutual-information helpers for the frozen Stage18 runtime.

The public scikit-learn estimators are intentionally treated as the reference
implementation.  The continuous-feature/discrete-target helper below performs
exactly the same preprocessing, noise injection, nearest-neighbour radius, and
Ross MI formula as ``mutual_info_classif`` for dense continuous features, but
vectorizes the one-dimensional searches across columns.  On the Stage18
numeric tabular folds this removes most of the granular-MI runtime while
preserving bit-for-bit scores in the locked environment.

The continuous-continuous workspace precomputes the two deterministic noisy
views used by one-column ``mutual_info_regression`` calls.  It still delegates
the final Kraskov estimate to scikit-learn's private reference kernel so the
mRMR redundancy values remain bit-exact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma
from sklearn.feature_selection._mutual_info import _compute_mi_cc
from sklearn.preprocessing import scale
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_X_y


def _column_searchsorted(sorted_values: np.ndarray, queries: np.ndarray, *, right: bool) -> np.ndarray:
    """Vectorized ``searchsorted`` over independent sorted columns."""

    n_rows = int(sorted_values.shape[0])
    low = np.zeros(queries.shape, dtype=np.int32)
    high = np.full(queries.shape, n_rows, dtype=np.int32)
    while True:
        active = low < high
        if not np.any(active):
            return low
        middle = (low + high) // 2
        safe_middle = np.minimum(middle, n_rows - 1)
        middle_values = np.take_along_axis(sorted_values, safe_middle, axis=0)
        move_right = middle_values <= queries if right else middle_values < queries
        low = np.where(active & move_right, middle + 1, low)
        high = np.where(active & ~move_right, middle, high)


def _continuous_discrete_chunk(
    values: np.ndarray,
    y: np.ndarray,
    *,
    n_neighbors: int,
) -> np.ndarray:
    """Exact Ross continuous/discrete MI for one feature chunk."""

    n_samples, n_features = values.shape
    label_counts = np.empty(n_samples, dtype=float)
    k_all = np.empty(n_samples, dtype=float)
    radii = np.empty_like(values)

    for label in np.unique(y):
        row_indices = np.flatnonzero(y == label)
        class_values = values[row_indices]
        count = len(row_indices)
        label_counts[row_indices] = count
        if count <= 1:
            k_all[row_indices] = 0
            radii[row_indices] = 0.0
            continue

        k = min(int(n_neighbors), count - 1)
        k_all[row_indices] = k
        order = np.argsort(class_values, axis=0, kind="stable")
        ordered = np.take_along_axis(class_values, order, axis=0)
        neighbour_distances = []
        for offset in range(1, k + 1):
            left = np.full_like(ordered, np.inf)
            left[offset:] = ordered[offset:] - ordered[:-offset]
            neighbour_distances.append(left)

            right = np.full_like(ordered, np.inf)
            right[:-offset] = ordered[offset:] - ordered[:-offset]
            neighbour_distances.append(right)

        candidates = np.stack(neighbour_distances, axis=0)
        kth_distance = np.partition(candidates, k - 1, axis=0)[k - 1]
        ordered_radii = np.nextafter(kth_distance, 0)
        class_radii = np.empty_like(ordered_radii)
        np.put_along_axis(class_radii, order, ordered_radii, axis=0)
        radii[row_indices] = class_radii

    valid_rows = label_counts > 1
    values = values[valid_rows]
    radii = radii[valid_rows]
    label_counts = label_counts[valid_rows]
    k_all = k_all[valid_rows]
    n_effective = int(values.shape[0])
    if n_effective == 0:
        return np.zeros(n_features, dtype=float)

    ordered_all = np.sort(values, axis=0)
    lower = _column_searchsorted(ordered_all, values - radii, right=False)
    upper = _column_searchsorted(ordered_all, values + radii, right=True)
    column_indices = np.broadcast_to(np.arange(n_features), values.shape)

    # ``nextafter`` makes the radius strictly smaller than the kth distance.
    # Adding/subtracting that radius can round back onto a boundary value, so
    # remove any rounded-in boundary rows exactly as KDTree's distance check
    # does.  Usually one pass is enough; the loop handles degenerate columns.
    while True:
        lower_safe = np.minimum(lower, n_effective - 1)
        lower_values = ordered_all[lower_safe, column_indices]
        bad_lower = (lower < n_effective) & (np.abs(values - lower_values) > radii)

        upper_safe = np.maximum(upper - 1, 0)
        upper_values = ordered_all[upper_safe, column_indices]
        bad_upper = (upper > 0) & (np.abs(values - upper_values) > radii)
        if not np.any(bad_lower) and not np.any(bad_upper):
            break
        lower += bad_lower
        upper -= bad_upper

    neighbour_counts = upper - lower
    output = np.empty(n_features, dtype=float)
    digamma_k = digamma(k_all)
    digamma_labels = digamma(label_counts)
    base_n = digamma(n_effective)
    for feature_index in range(n_features):
        estimate = (
            base_n
            + np.mean(digamma_k)
            - np.mean(digamma_labels)
            - np.mean(digamma(neighbour_counts[:, feature_index]))
        )
        output[feature_index] = max(0.0, estimate)
    return output


def mutual_info_classif_continuous_exact(
    X,
    y,
    *,
    random_state=None,
    n_neighbors: int = 3,
    target_chunk_bytes: int = 64 * 1024 * 1024,
) -> np.ndarray:
    """Bit-exact dense-continuous equivalent of ``mutual_info_classif``.

    This function is valid for a discrete target with one or more classes.  It
    is deliberately narrow: sparse/discrete feature columns are not accepted.
    """

    X, y = check_X_y(X, y, accept_sparse=False, y_numeric=False)
    if int(n_neighbors) < 1:
        raise ValueError("n_neighbors must be at least 1")
    X = X.astype(np.float64, copy=True)
    n_samples, n_features = X.shape
    if n_features == 0:
        return np.empty(0, dtype=float)

    # Match sklearn.feature_selection._mutual_info._estimate_mi exactly,
    # including the advanced-indexing assignment and RNG draw shape.
    continuous_mask = np.ones(n_features, dtype=bool)
    X[:, continuous_mask] = scale(
        X[:, continuous_mask],
        with_mean=False,
        copy=False,
    )
    rng = check_random_state(random_state)
    means = np.maximum(1, np.mean(np.abs(X[:, continuous_mask]), axis=0))
    X[:, continuous_mask] += (
        1e-10
        * means
        * rng.standard_normal(size=(n_samples, np.sum(continuous_mask)))
    )

    # Radius construction temporarily holds roughly 10 float/int arrays for a
    # chunk.  Cap the chunk to keep peak memory predictable on large datasets.
    bytes_per_column = max(1, n_samples * 8 * 12)
    chunk_size = max(1, min(n_features, int(target_chunk_bytes // bytes_per_column)))
    result = np.empty(n_features, dtype=float)
    for start in range(0, n_features, chunk_size):
        stop = min(n_features, start + chunk_size)
        result[start:stop] = _continuous_discrete_chunk(
            X[:, start:stop],
            y,
            n_neighbors=int(n_neighbors),
        )
    return result


@dataclass(frozen=True)
class ContinuousMIWorkspace:
    """Preprocessed views for exact repeated one-column MI regression calls."""

    predictor_values: np.ndarray
    target_values: np.ndarray
    n_neighbors: int

    @classmethod
    def from_matrix(cls, X, *, random_state=None, n_neighbors: int = 3):
        X = np.asarray(X, dtype=float)
        scaled = scale(X, with_mean=False, copy=True)
        means = np.maximum(1, np.mean(np.abs(scaled), axis=0))
        rng = check_random_state(random_state)
        predictor_noise = rng.standard_normal(X.shape[0])
        target_noise = rng.standard_normal(X.shape[0])
        predictor_values = scaled + 1e-10 * means * predictor_noise[:, None]
        target_values = scaled + 1e-10 * means * target_noise[:, None]
        return cls(
            predictor_values=np.asarray(predictor_values, dtype=float),
            target_values=np.asarray(target_values, dtype=float),
            n_neighbors=int(n_neighbors),
        )

    def directed(self, predictor_index: int, target_index: int) -> float:
        return float(
            _compute_mi_cc(
                self.predictor_values[:, int(predictor_index)],
                self.target_values[:, int(target_index)],
                self.n_neighbors,
            )
        )

    def symmetric(self, left: int, right: int) -> float:
        first = self.directed(left, right)
        second = self.directed(right, left)
        return float((first + second) / 2.0)
