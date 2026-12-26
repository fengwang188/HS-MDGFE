"""End-to-end, fold-local HS-MDGFE classifier."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.models.classifiers import make_classifier

from .constants import METRIC_NAMES
from .granular_expansion import GranularExpansion
from .granular_selection import GranularMISelector
from .hybrid_sampling import HybridRUSSMOTE
from .mrmr import MRMRSelector
from .preprocessing import FoldPreprocessor
from .prototypes import ClassAwarePrototypes
from .validation import validate_binary_y, validate_finite


class HSMDGFEClassifier(ClassifierMixin, BaseEstimator):
    """Paper-aligned estimator whose ``fit`` receives one outer training fold only.

    The feature-learning path is exposed through :meth:`fit_transform_only` so a
    split-safe evaluator can fit it once and reuse the resulting matrices across
    classifier candidates.  ``fit`` still follows the legacy order exactly:
    feature learning first, then classifier fitting.
    """

    def __init__(
        self,
        classifier="rbf_svm",
        classifier_params=None,
        selected_raw_features=6,
        prototype_count_per_class=2,
        majority_ratio=2.0,
        smote_k_neighbors=5,
        granular_top_k=50,
        granular_gate=1.0,
        granular_redundancy_lambda=0.0,
        metrics=METRIC_NAMES,
        original_selector="mrmr",
        numeric_features=None,
        categorical_features=None,
        random_state=42,
    ):
        self.classifier = classifier
        self.classifier_params = classifier_params
        self.selected_raw_features = selected_raw_features
        self.prototype_count_per_class = prototype_count_per_class
        self.majority_ratio = majority_ratio
        self.smote_k_neighbors = smote_k_neighbors
        self.granular_top_k = granular_top_k
        self.granular_gate = granular_gate
        self.granular_redundancy_lambda = granular_redundancy_lambda
        self.metrics = metrics
        self.original_selector = original_selector
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.random_state = random_state

    def fit_transform_only(self, X, y):
        """Fit only the classifier-independent HS-MDGFE feature pipeline.

        This method intentionally performs the same operations, in the same
        order, as the pre-classifier portion of the legacy :meth:`fit` method.
        It stores the balanced training matrix and labels so downstream
        classifiers can be fitted independently without refitting mRMR,
        prototypes, sampling, granular expansion, MI selection, or scaling.
        """

        y = np.asarray(y, dtype=int)
        validate_binary_y(y)
        self.fit_events_ = []

        self.preprocessor_ = FoldPreprocessor(
            self.numeric_features,
            self.categorical_features,
        )
        X_prepared = self.preprocessor_.fit_transform(X, y)
        self.fit_events_.append("preprocessor_fit")

        self.original_selector_ = self._make_original_selector()
        X_selected = self.original_selector_.fit_transform(X_prepared, y)
        self.fit_events_.append("original_selector_fit")

        self.prototypes_ = ClassAwarePrototypes(
            self.prototype_count_per_class,
            self.random_state,
        )
        self.prototypes_.fit(X_selected, y)
        self.fit_events_.append("prototypes_fit_before_sampling")
        centers, center_labels = self.prototypes_.get_prototypes()

        self.sampler_ = HybridRUSSMOTE(
            self.majority_ratio,
            self.smote_k_neighbors,
            self.random_state,
        )
        sampled = self.sampler_.fit_resample(X_selected, y)
        X_balanced, y_balanced = sampled.X, sampled.y
        self.X_balanced_ = np.asarray(X_balanced, dtype=float).copy()
        self.y_balanced_ = np.asarray(y_balanced, dtype=int).copy()
        self.fit_events_.append("hybrid_sampling_fit_resample")

        self.expander_ = GranularExpansion(self.metrics)
        self.expander_.fit(
            X_balanced,
            y_balanced,
            prototypes=centers,
            prototype_labels=center_labels,
        )
        granular = self.expander_.transform(X_balanced)
        self.fit_events_.append("granular_expansion_fit")

        self.granular_selector_ = GranularMISelector(
            self.granular_top_k,
            self.random_state,
            redundancy_lambda=self.granular_redundancy_lambda,
        )
        granular_selected = self.granular_selector_.fit_transform(
            granular,
            y_balanced,
        )
        self.fit_events_.append("granular_selector_fit")

        combined = np.column_stack([X_balanced, float(self.granular_gate) * granular_selected])
        self.final_scaler_ = StandardScaler().fit(combined)
        final_train = self.final_scaler_.transform(combined)
        self.final_train_ = np.asarray(final_train, dtype=float).copy()
        self.fit_events_.append("final_scaler_fit")

        self.classes_ = np.asarray([0, 1])
        self.n_features_in_ = X.shape[1]
        self._refresh_diagnostics(sampled, granular)
        return self

    def fit(self, X, y):
        self.fit_transform_only(X, y)
        if isinstance(self.classifier, str):
            self.classifier_ = make_classifier(
                self.classifier,
                random_state=self.random_state,
                **(self.classifier_params or {}),
            )
        else:
            self.classifier_ = clone(self.classifier)
        self.classifier_.fit(self.final_train_, self.y_balanced_)
        self.fit_events_.append("classifier_fit")
        self.diagnostics_["fit_events"] = list(self.fit_events_)
        return self

    def _refresh_diagnostics(self, sampled, granular):
        self.diagnostics_ = {
            "fit_events": list(self.fit_events_),
            "sampling": sampled.statistics,
            "selected_original_indices": self._selected_indices().tolist(),
            "selected_granular_indices": self.granular_selector_.get_support(
                indices=True
            ).tolist(),
            "candidate_granular_count": granular.shape[1],
            "granular_gate": float(self.granular_gate),
            "granular_redundancy_lambda": float(self.granular_redundancy_lambda),
            "redundancy_penalized_count": int(getattr(self.granular_selector_, "redundancy_penalized_count_", 0)),
            "final_feature_count": self.final_train_.shape[1],
            "final_train_rows": self.final_train_.shape[0],
        }

    def _make_original_selector(self):
        if self.original_selector == "mrmr":
            return MRMRSelector(self.selected_raw_features, self.random_state)
        if self.original_selector == "mi":
            return _MIOriginalSelector(
                self.selected_raw_features,
                self.random_state,
            )
        raise ValueError("original_selector must be either 'mrmr' or 'mi'.")

    def _selected_indices(self):
        return self.original_selector_.get_support(indices=True)

    def transform_features(self, X):
        """Transform evaluation rows with the fitted feature pipeline only."""

        check_is_fitted(self, "final_scaler_")
        prepared = self.preprocessor_.transform(X)
        selected = self.original_selector_.transform(prepared)
        granular = self.expander_.transform(selected)
        granular_selected = self.granular_selector_.transform(granular)
        combined = np.column_stack([selected, float(self.granular_gate) * granular_selected])
        validate_finite(combined, "final features")
        return self.final_scaler_.transform(combined)

    def _transform_final(self, X):
        """Backward-compatible private alias used by existing code/tests."""

        return self.transform_features(X)

    def predict(self, X):
        check_is_fitted(self, "classifier_")
        return self.classifier_.predict(self.transform_features(X))

    def predict_proba(self, X):
        check_is_fitted(self, "classifier_")
        final = self.transform_features(X)
        if hasattr(self.classifier_, "predict_proba"):
            return self.classifier_.predict_proba(final)
        raise AttributeError(
            "The underlying classifier does not natively support predict_proba; use decision_function for continuous AUC scores."
        )

    def decision_function(self, X):
        check_is_fitted(self, "classifier_")
        final = self.transform_features(X)
        if hasattr(self.classifier_, "decision_function"):
            return self.classifier_.decision_function(final)
        return self.classifier_.predict_proba(final)[:, 1]


class _MIOriginalSelector(BaseEstimator):
    """Internal deterministic MI selector used only for the A2 ablation."""

    def __init__(self, n_features=6, random_state=42):
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X, y):
        scores = mutual_info_classif(X, y, random_state=self.random_state)
        self.selected_indices_ = np.argsort(-scores, kind="stable")[:
            min(self.n_features, X.shape[1])
        ]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.selected_indices_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def get_support(self, indices=False):
        if indices:
            return self.selected_indices_.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_indices_] = True
        return mask
