"""Three classification approaches for multi-class gesture detection."""

import numpy as np
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from .features import extract_multichannel


# =============================================================================
# Approach A: DTW Template Matching (nearest template)
# =============================================================================

def normalize_sample(sample):
    """Normalize a sample to zero mean and unit variance per channel.

    Args:
        sample: ndarray of shape (n_channels, n_points) — raw sensor sample.

    Returns:
        ndarray of shape (n_channels, n_points) — normalized sample.
    """
    mean = sample.mean(axis=1, keepdims=True)
    std = sample.std(axis=1, keepdims=True)
    std[std == 0] = 1  # avoid division by zero
    return (sample - mean) / std


def compute_templates(X, labels):
    """Compute mean template per class.

    Args:
        X: ndarray of shape (n_samples, n_channels, n_points) — sensor samples.
        labels: array-like of shape (n_samples,) — class label per sample.

    Returns:
        dict mapping class label -> ndarray of shape (n_points, n_channels).
    """
    templates = {}
    for cls in np.unique(labels):
        normed = np.array([normalize_sample(s) for s in X[labels == cls]])
        templates[cls] = normed.mean(axis=0).T  # (n_points, n_channels)
    return templates


def dtw_distance(sample, template):
    """Compute DTW distance between a sample and a class template.

    Args:
        sample: ndarray of shape (n_channels, n_points) — raw sensor sample.
        template: ndarray of shape (n_points, n_channels) — mean class template from compute_templates().

    Returns:
        float — DTW distance after normalizing the sample.
    """
    sample_norm = normalize_sample(sample)
    dist, _ = fastdtw(sample_norm.T, template, dist=euclidean)
    return dist


class DTWClassifier:
    """Nearest-template DTW classifier.

    Works with any number of channels (3 for accel, 6 for accel+gyro, etc.).
    """

    def __init__(self):
        self.templates = None

    def fit(self, X, labels):
        """Compute per-class mean templates from training data.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).
            labels: array-like of shape (n_samples,) — class label per sample.

        Returns:
            self
        """
        self.templates = compute_templates(X, labels)
        return self

    def predict_one(self, sample):
        """Predict the class of a single sample by nearest DTW template.

        Args:
            sample: ndarray of shape (n_channels, n_points).

        Returns:
            str — predicted class label.
        """
        dists = {cls: dtw_distance(sample, tmpl) for cls, tmpl in self.templates.items()}
        return min(dists, key=dists.get)

    def predict(self, X):
        """Predict class labels for multiple samples.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).

        Returns:
            ndarray of shape (n_samples,) — predicted class labels.
        """
        if self.templates is None:
            raise RuntimeError("Call fit() before predict()")
        return np.array([self.predict_one(sample) for sample in X])


# =============================================================================
# Approach B: Nearest Centroid in Feature Space
# =============================================================================

class NearestCentroidClassifier:
    """Nearest centroid classifier using extracted features.

    Works with any number of channels (must be multiple of 3).
    """

    def __init__(self):
        self.centroids = {}
        self.scaler = None

    def fit(self, X, labels):
        """Compute per-class centroids in scaled feature space.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).
               n_channels must be a multiple of 3.
            labels: array-like of shape (n_samples,) — class label per sample.

        Returns:
            self
        """
        F = extract_multichannel(X)
        self.scaler = StandardScaler().fit(F)
        F_scaled = self.scaler.transform(F)
        self.centroids = {
            cls: F_scaled[labels == cls].mean(axis=0)
            for cls in np.unique(labels)
        }
        return self

    def _predict_one_feat(self, feat_scaled):
        """Predict the class for a single scaled feature vector.

        Args:
            feat_scaled: ndarray of shape (n_features,).

        Returns:
            str — predicted class label.
        """
        dists = {cls: np.linalg.norm(feat_scaled - c) for cls, c in self.centroids.items()}
        return min(dists, key=dists.get)

    def predict(self, X):
        """Predict class labels for multiple samples.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).

        Returns:
            ndarray of shape (n_samples,) — predicted class labels.
        """
        if self.scaler is None or not self.centroids:
            raise RuntimeError("Call fit() before predict()")
        F = extract_multichannel(X)
        F_scaled = self.scaler.transform(F)
        return np.array([self._predict_one_feat(row) for row in F_scaled])


# =============================================================================
# Approach C: ML Classifiers (SVM + Random Forest)
# =============================================================================

MODEL_DEFAULTS = {
    "svm": {"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced"},
    "rf": {"n_estimators": 100, "random_state": 42, "max_depth": 3, "class_weight": "balanced"},
}

MODEL_CLASSES = {
    "svm": SVC,
    "rf": RandomForestClassifier,
}


class MLClassifier(BaseEstimator, ClassifierMixin):
    """ML classifier using extracted features.

    Wraps the full pipeline: feature extraction -> scaling -> classification.
    Works with any number of channels (must be multiple of 3).
    """

    def __init__(self, model_type="rf", **model_params):
        """
        Args:
            model_type: str — "svm" or "rf" (default "rf").
            **model_params: Hyperparameters to pass to the model.
                           These override the defaults in MODEL_DEFAULTS.

        Examples:
            >>> clf = MLClassifier("svm")  # Use defaults
            >>> clf = MLClassifier("svm", C=100, kernel="linear")  # Custom params
            >>> clf = MLClassifier("rf", n_estimators=500, max_depth=10)
        """
        if model_type not in MODEL_CLASSES:
            raise ValueError(f"Unknown model type: {model_type}. Expected one of {list(MODEL_CLASSES.keys())}")
        self.model_type = model_type
        self._init_params = model_params  # Store for get_params/set_params
        self.model_params = {**MODEL_DEFAULTS[model_type], **model_params}
        self.scaler = None
        self.model = None

    def get_params(self, deep=True):
        """Get parameters for sklearn compatibility."""
        return {"model_type": self.model_type, **self._init_params}

    def set_params(self, **params):
        """Set parameters for sklearn compatibility."""
        if "model_type" in params:
            new_type = params.pop("model_type")
            if new_type != self.model_type:
                self.model_type = new_type
                self._init_params = {}  # reset model-specific params on type change
        self._init_params.update(params)  # merge, not replace, to preserve existing params
        self.model_params = {**MODEL_DEFAULTS[self.model_type], **self._init_params}
        return self

    def fit(self, X, labels):
        """Extract features, scale them, and train the model.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).
               n_channels must be a multiple of 3 (e.g., 3 for accel, 6 for accel+gyro, 9 for all).
            labels: array-like of shape (n_samples,) — class label per sample.

        Returns:
            self
        """
        F = extract_multichannel(X)
        self.scaler = StandardScaler().fit(F)
        F_scaled = self.scaler.transform(F)
        self.model = MODEL_CLASSES[self.model_type](**self.model_params)
        self.model.fit(F_scaled, labels)
        return self

    def predict(self, X):
        """Predict class labels for multiple samples.

        Args:
            X: ndarray of shape (n_samples, n_channels, n_points).

        Returns:
            ndarray of shape (n_samples,) — predicted class labels.
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Call fit() before predict()")
        F = extract_multichannel(X)
        F_scaled = self.scaler.transform(F)
        return self.model.predict(F_scaled)
