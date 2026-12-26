"""The nine two-dimensional relations defined in the paper."""

import numpy as np

from .constants import EPSILON, METRIC_NAMES


def pairwise_relations(X_pair, prototype_pair, metrics=METRIC_NAMES, epsilon=EPSILON):
    """Return one column per requested metric for each row of a 2-D pair."""
    u = np.asarray(X_pair, dtype=float)
    v = np.asarray(prototype_pair, dtype=float).reshape(1, 2)
    delta = u - v
    abs_delta = np.abs(delta)
    dot = np.sum(u * v, axis=1)
    norm_product = np.linalg.norm(u, axis=1) * np.linalg.norm(v)
    values = {
        "manhattan": np.sum(abs_delta, axis=1),
        "euclidean": np.sqrt(np.sum(delta**2, axis=1)),
        "squared_euclidean": np.sum(delta**2, axis=1),
        "cosine_distance": 1.0 - dot / (norm_product + epsilon),
        "chebyshev": np.max(abs_delta, axis=1),
        "canberra": np.sum(abs_delta / (np.abs(u) + np.abs(v) + epsilon), axis=1),
        "bray_curtis": np.sum(abs_delta, axis=1)
        / (np.sum(np.abs(u) + np.abs(v), axis=1) + epsilon),
        "ochiai": dot / (norm_product + epsilon),
        "product": dot,
    }
    unknown = set(metrics) - set(values)
    if unknown:
        raise ValueError(f"Unknown granular measure: {sorted(unknown)}")
    return np.column_stack([values[name] for name in metrics])
