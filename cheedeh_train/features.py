"""Feature extraction for gesture classification."""

import numpy as np
from scipy.signal import find_peaks


def extract_features(x, y, z):
    """Extract features from a single resampled gesture (3 arrays of shape (n_points,)).

    Returns a 1D numpy array of features.
    """
    n = len(x)
    axes = {"x": x, "y": y, "z": z}
    features = []

    # --- Statistical features per axis ---
    for a in axes.values():
        features.extend([a.mean(), a.std(), a.min(), a.max(), a.max() - a.min()])

    # --- Energy features ---
    energies = [np.sum(a**2) for a in axes.values()]
    features.extend(energies)

    total_energy = sum(energies)
    if total_energy > 0:
        features.extend(e / total_energy for e in energies)
    else:
        features.extend([1 / 3] * 3)

    # --- Temporal features ---
    for a in axes.values():
        zc = np.sum(np.diff(np.sign(a)) != 0)
        # height=1.0 is calibrated for accelerometer scale (m/s²).
        # It is intentionally reused unchanged across all channel types (gyro, gravity)
        # for feature consistency — the same definition must be used at training and inference.
        peaks, _ = find_peaks(np.abs(a), height=1.0)
        features.extend([
            zc,
            len(peaks),
            peaks[0] / n if len(peaks) > 0 else -1,
        ])

    # --- Shape features: inter-axis correlations ---
    for a1, a2 in [(x, y), (x, z), (y, z)]:
        if a1.std() > 0 and a2.std() > 0:
            features.append(np.corrcoef(a1, a2)[0, 1])
        else:
            features.append(0)

    # --- Direction reversals per axis ---
    for a in axes.values():
        features.append(np.sum(np.diff(np.sign(np.diff(a))) != 0))

    # --- Magnitude profile features ---
    mag = np.sqrt(x**2 + y**2 + z**2)
    features.append(mag.max())
    features.append(np.argmax(mag) / n)  # when peak occurs (fraction)
    features.append(mag.mean())
    features.append(mag.std())

    # --- Segment-based features (captures temporal evolution of gesture) ---
    seg_size = n // 3
    segments = [
        (0, seg_size),
        (seg_size, 2 * seg_size),
        (2 * seg_size, n),
    ]
    for start, end in segments:
        seg_means = [a[start:end].mean() for a in (x, y, z)]
        features.extend(seg_means)
        features.append(np.sqrt(sum(m**2 for m in seg_means)))

    return np.array(features, dtype=float)


def extract_all(X):
    """Extract features from all samples. X shape: (n_samples, 3, n_points).

    Returns (n_samples, n_features) array.
    """
    result = np.array([extract_features(X[i, 0], X[i, 1], X[i, 2]) for i in range(X.shape[0])])
    if len(result) > 0:
        n_actual = result.shape[1]
        assert n_actual == len(ALL_FEATURE_INDICES), (
            f"Feature count mismatch: extract_features produced {n_actual} features "
            f"but ALL_FEATURE_INDICES has {len(ALL_FEATURE_INDICES)}. "
            "Update ALL_FEATURE_INDICES and FEATURE_GROUPS to match."
        )
    return result


# Feature group index ranges (52 features total).
# These must match the extraction order in extract_features.
FEATURE_GROUPS = {
    "statistical": list(range(0, 15)),    # per-axis mean/std/min/max/range
    "energy": list(range(15, 18)),        # per-axis energy
    "energy_ratio": list(range(18, 21)),  # per-axis energy ratio
    "temporal": list(range(21, 30)),      # zero crossings, peak count, time to first peak
    "shape": list(range(30, 33)),         # inter-axis correlations
    "reversals": list(range(33, 36)),     # direction reversals per axis
    "magnitude": list(range(36, 40)),     # magnitude profile stats
    "segment": list(range(40, 52)),       # 3-segment means
}

# ALL_FEATURE_INDICES must stay in sync with the number of features produced by
# extract_features. The runtime assertion in extract_all enforces this at first call.
ALL_FEATURE_INDICES = list(range(52))


def extract_multichannel(X):
    """Extract features from multi-channel data by applying extract_all in groups of 3 channels.

    Each group of 3 channels is treated as (x, y, z) and the full 52-feature extraction is
    applied independently. Results are horizontally concatenated.

    Args:
        X: ndarray of shape (n_samples, n_channels, n_points) — n_channels must be a multiple of 3.

    Returns:
        ndarray of shape (n_samples, 52 * (n_channels // 3)).
    """
    n_channels = X.shape[1]
    if n_channels % 3 != 0:
        raise ValueError(f"n_channels must be a multiple of 3, got {n_channels}")
    parts = [extract_all(X[:, i:i + 3, :]) for i in range(0, n_channels, 3)]
    return np.hstack(parts)


def get_feature_names():
    """Return list of feature names matching extract_features output order."""
    names = []
    for axis in ["x", "y", "z"]:
        names.extend([f"{axis}_mean", f"{axis}_std", f"{axis}_min", f"{axis}_max", f"{axis}_range"])
    for axis in ["x", "y", "z"]:
        names.append(f"{axis}_energy")
    for axis in ["x", "y", "z"]:
        names.append(f"{axis}_energy_ratio")
    for axis in ["x", "y", "z"]:
        names.extend([f"{axis}_zero_cross", f"{axis}_peak_count", f"{axis}_time_first_peak"])
    names.extend(["corr_xy", "corr_xz", "corr_yz"])
    for axis in ["x", "y", "z"]:
        names.append(f"{axis}_reversals")
    names.extend(["mag_max", "mag_peak_time", "mag_mean", "mag_std"])
    for seg in [1, 2, 3]:
        names.extend([f"seg{seg}_x_mean", f"seg{seg}_y_mean", f"seg{seg}_z_mean", f"seg{seg}_mag_mean"])
    return names
