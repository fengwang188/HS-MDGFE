# HS-MDGFE

HS-MDGFE (Hybrid Sampling with Multi-Distance Granular Feature Expansion) is a fold-local preprocessing and classification pipeline for binary imbalanced tabular data.

Within each training fold, HS-MDGFE applies unresampled Stage-1 mRMR feature selection, extracts class-balanced multi-prototype anchors via within-class *k*-means prior to undersampling, balances sample counts with moderate RUS-SMOTE, computes nine pairwise distance and relation measures against all prototypes, and selects the top mutual-information granular features before joint standardization.

## Installation

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the standalone example:

```bash
python examples/quickstart.py
```

To fit HS-MDGFE inside a training fold:

```python
from src.algorithm.pipeline import HSMDGFEClassifier

clf = HSMDGFEClassifier(
    classifier="logistic_regression",
    selected_raw_features=6,
    prototype_count_per_class=2,
    majority_ratio=2.0,
    smote_k_neighbors=5,
    granular_top_k=50,
    random_state=42,
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]
```

Supported classifier keys in `src/models/classifiers.py` are `"gaussian_nb"`, `"knn"`, `"logistic_regression"`, `"linear_svc"`, `"mlp"`, and `"rbf_svm"`. By default, label `1` is the minority class and label `0` is the majority class.

## Structure

- `src/algorithm/` — core HS-MDGFE components (`mrmr.py`, `prototypes.py`, `hybrid_sampling.py`, `granular_metrics.py`, `granular_expansion.py`, `granular_selection.py`, `preprocessing.py`, `pipeline.py`)
- `src/features/` — vectorized nine-measure granular expansion kernel
- `src/models/` — downstream classifier wrappers
- `examples/` — minimal runnable example
- `tests/` — unit tests for each core component

## Tests

```bash
python -m pytest -q
```
