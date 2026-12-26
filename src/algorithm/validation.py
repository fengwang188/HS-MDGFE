"""Validation helpers shared by loaders and estimators."""

import numpy as np


def validate_binary_y(y):
    labels = np.unique(np.asarray(y))
    if not np.array_equal(labels, [0, 1]):
        raise ValueError(f"Labels must be explicitly mapped to 0/1 beforehand; found {labels.tolist()}.")
    counts = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if counts[1] >= counts[0]:
        raise ValueError("Label 1 in training data must denote the minority class.")


def validate_finite(X, context="feature matrix"):
    if not np.isfinite(np.asarray(X, dtype=float)).all():
        raise ValueError(f"{context} contains NaN or infinite values.")
