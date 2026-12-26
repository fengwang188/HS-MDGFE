import numpy as np

from src.algorithm.constants import METRIC_NAMES
from src.algorithm.granular_metrics import pairwise_relations


def test_nine_metrics_match_hand_calculation():
    values = pairwise_relations(np.array([[1.0, 2.0]]), np.array([3.0, 4.0]))[0]
    dot = 11.0
    norm_product = np.sqrt(5) * 5
    expected = [
        4.0, np.sqrt(8), 8.0, 1 - dot / norm_product, 2.0,
        2 / 4 + 2 / 6, 4 / 10, dot / norm_product, dot,
    ]
    assert len(METRIC_NAMES) == 9
    assert np.allclose(values, expected, atol=1e-10)
