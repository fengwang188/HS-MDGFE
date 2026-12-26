"""Fold-local preprocessing for numeric and optional categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """Fit imputation, encoding and scaling only on the supplied training fold."""

    def __init__(self, numeric_features=None, categorical_features=None):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features

    def fit(self, X, y=None):
        frame = self._frame(X)
        numeric = list(self.numeric_features or frame.select_dtypes(include=np.number).columns)
        categorical = list(
            self.categorical_features
            or [column for column in frame.columns if column not in numeric]
        )
        transformers = []
        if numeric:
            transformers.append(
                ("numeric", Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]), numeric)
            )
        if categorical:
            transformers.append(
                ("categorical", Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]), categorical)
            )
        if not transformers:
            raise ValueError("No usable features in the dataset.")
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.transformer_ = ColumnTransformer(transformers, remainder="drop")
        self.transformer_.fit(frame, y)
        self.output_feature_names_ = list(self.transformer_.get_feature_names_out())
        return self

    def transform(self, X):
        values = np.asarray(self.transformer_.transform(self._frame(X)), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("NaN or infinite values remain after preprocessing.")
        return values

    @staticmethod
    def _frame(X):
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.output_feature_names_, dtype=object)
