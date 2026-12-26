import numpy as np
import pytest

from src.algorithm.exceptions import InsufficientMinorityError
from src.algorithm.hybrid_sampling import HybridRUSSMOTE


def test_hybrid_sampler_balances_and_records_provenance():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 3))
    y = np.array([0] * 24 + [1] * 6)
    result = HybridRUSSMOTE(2, 3, 42).fit_resample(X, y)
    assert np.bincount(result.y).tolist() == [12, 12]
    assert len(result.provenance) == len(result.y)
    assert result.statistics["synthetic_count"] == 6


def test_hybrid_sampler_rejects_one_minority_sample():
    with pytest.raises(InsufficientMinorityError):
        HybridRUSSMOTE().fit_resample(np.arange(20).reshape(10, 2), [0] * 9 + [1])
