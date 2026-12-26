"""The six classifiers specified in the manuscript."""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC

CLASSIFIER_NAMES = ("gaussian_nb", "knn", "logistic_regression", "linear_svc", "mlp", "rbf_svm")


def _validate_standard_parameters(name, params):
    """Reject imbalance handling in classifiers; samplers are the sole handler."""
    if name in {"logistic_regression", "linear_svc", "rbf_svm"} and params.get("class_weight") is not None:
        raise ValueError("Classifiers must not set class_weight; imbalance must be handled solely by samplers.")
    if name == "gaussian_nb" and params.get("priors") is not None:
        raise ValueError("GaussianNB must not set priors; imbalance must be handled solely by samplers.")
    if name == "knn" and params.get("weights", "uniform") != "uniform":
        raise ValueError("KNN must use weights='uniform'; distance weighting is not permitted.")
    if name == "rbf_svm" and params.get("probability", True) is not True:
        raise ValueError("RBF-SVM must set probability=True to follow the unified protocol.")


def make_classifier(name, random_state=42, **params):
    name = name.lower()
    _validate_standard_parameters(name, params)
    defaults = {
        "gaussian_nb": (GaussianNB, {}),
        "knn": (KNeighborsClassifier, {"n_neighbors": 5, "weights": "uniform"}),
        "logistic_regression": (LogisticRegression, {"C": 1.0, "max_iter": 1000, "random_state": random_state, "class_weight": None}),
        "linear_svc": (LinearSVC, {"C": 1.0, "random_state": random_state, "class_weight": None}),
        "mlp": (MLPClassifier, {"hidden_layer_sizes": (50,), "early_stopping": True, "max_iter": 1000, "random_state": random_state}),
        "rbf_svm": (SVC, {"kernel": "rbf", "C": 1.0, "gamma": "scale", "probability": True, "class_weight": None, "random_state": random_state}),
    }
    if name not in defaults:
        raise ValueError(f"Unknown classifier {name!r}; allowed values are {sorted(defaults)}.")
    cls, base = defaults[name]
    return cls(**(base | params))
