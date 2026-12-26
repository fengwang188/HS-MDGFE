import numpy as np

from src.algorithm.mrmr import MRMRSelector


def test_mrmr_is_deterministic_and_has_history():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 5))
    y = (X[:, 0] > 0).astype(int)
    one = MRMRSelector(3, 42).fit(X, y)
    two = MRMRSelector(3, 42).fit(X, y)
    assert np.array_equal(one.get_support(indices=True), two.get_support(indices=True))
    assert len(one.history_) == 3
    assert one.transform(X).shape == (80, 3)
