import numpy as np
import pandas as pd

from src.algorithm.preprocessing import FoldPreprocessor


def test_fold_preprocessor_imputes_and_handles_unknown_category():
    train = pd.DataFrame({"n": [1.0, np.nan, 3.0], "c": ["a", "b", "a"]})
    test = pd.DataFrame({"n": [1000.0], "c": ["unseen"]})
    processor = FoldPreprocessor(["n"], ["c"]).fit(train)
    transformed = processor.transform(test)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_test_value_does_not_change_train_scaler_mean():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    processor = FoldPreprocessor(["x"], []).fit(train)
    mean = processor.transformer_.named_transformers_["numeric"].named_steps["scaler"].mean_[0]
    processor.transform(pd.DataFrame({"x": [99999.0]}))
    assert mean == 1.0
