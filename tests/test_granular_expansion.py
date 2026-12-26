import numpy as np

from src.algorithm.granular_expansion import GranularExpansion


def test_candidate_dimension_formula():
    X = np.arange(20, dtype=float).reshape(5, 4)
    prototypes = np.arange(16, dtype=float).reshape(4, 4)
    labels = np.array([0, 0, 1, 1])
    expansion = GranularExpansion().fit(X, prototypes=prototypes, prototype_labels=labels)
    output = expansion.transform(X)
    assert output.shape == (5, 6 * 4 * 9)
    assert output.shape[1] == len(expansion.get_feature_names_out())
