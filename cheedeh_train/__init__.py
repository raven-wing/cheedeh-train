"""cheedeh-train: ML pipeline for IMU gesture classification."""

from .classify import DTWClassifier, MLClassifier, NearestCentroidClassifier
from .features import extract_all, extract_multichannel, get_feature_names

__version__ = "0.1.0"

__all__ = [
    "DTWClassifier",
    "MLClassifier",
    "NearestCentroidClassifier",
    "extract_all",
    "extract_multichannel",
    "get_feature_names",
]
