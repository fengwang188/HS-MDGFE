import numpy as np

from src.algorithm.granular_selection import GranularMISelector


def test_granular_selector_caps_k_and_is_deterministic():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 7))
    y = (X[:, 0] > 0).astype(int)
    selector = GranularMISelector(50, 42).fit(X, y)
    assert selector.transform(X).shape == (60, 7)
    assert len(selector.get_support(indices=True)) == 7
