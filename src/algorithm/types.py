"""Typed result containers used by the implementation."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    positive_label: Any
    negative_label: Any
    dataset_id: str
    name: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplingResult:
    X: np.ndarray
    y: np.ndarray
    provenance: pd.DataFrame
    statistics: dict[str, Any]
