"""Vectorized, order-preserving implementation of the nine granular relations."""
from itertools import combinations

import numpy as np

from src.algorithm.constants import EPSILON, METRIC_NAMES


def granular_relations_vectorized(X, prototypes, metrics=METRIC_NAMES, epsilon=EPSILON):
    """Return legacy-order pair/prototype/metric columns using float64 broadcasting."""
    X = np.asarray(X, dtype=float)
    P = np.asarray(prototypes, dtype=float)
    pairs = np.asarray(list(combinations(range(X.shape[1]), 2)), dtype=int)
    pair_x = X[:, pairs]                 # rows, pairs, 2
    pair_p = P[:, pairs].transpose(1, 0, 2)  # pairs, prototypes, 2
    delta = pair_x[:, :, None, :] - pair_p[None, :, :, :]
    absolute = np.abs(delta)
    dot = np.sum(pair_x[:, :, None, :] * pair_p[None, :, :, :], axis=-1)
    norms = np.linalg.norm(pair_x, axis=-1)[:, :, None] * np.linalg.norm(pair_p, axis=-1)[None, :, :]
    values = {
        "manhattan": np.sum(absolute, axis=-1),
        "euclidean": np.sqrt(np.sum(delta**2, axis=-1)),
        "squared_euclidean": np.sum(delta**2, axis=-1),
        "cosine_distance": 1.0 - dot / (norms + epsilon),
        "chebyshev": np.max(absolute, axis=-1),
        "canberra": np.sum(absolute / (np.abs(pair_x[:, :, None, :]) + np.abs(pair_p[None, :, :, :]) + epsilon), axis=-1),
        "bray_curtis": np.sum(absolute, axis=-1) / (np.sum(np.abs(pair_x[:, :, None, :]) + np.abs(pair_p[None, :, :, :]), axis=-1) + epsilon),
        "ochiai": dot / (norms + epsilon),
        "product": dot,
    }
    unknown = set(metrics) - set(values)
    if unknown:
        raise ValueError(f"Unknown granular metrics: {sorted(unknown)}")
    return np.stack([values[name] for name in metrics], axis=-1).reshape(X.shape[0], -1)
