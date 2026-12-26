import numpy as np

from src.algorithm.prototypes import ClassAwarePrototypes


def test_prototypes_are_class_ordered_and_capped():
    X = np.array([[0.0, 0.0], [0.1, 0.1], [2.0, 2.0]])
    y = np.array([0, 0, 1])
    model = ClassAwarePrototypes(2, 42).fit(X, y)
    centers, labels = model.get_prototypes()
    assert centers.shape == (3, 2)
    assert labels.tolist() == [0, 0, 1]
