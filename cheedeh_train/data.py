"""Data loading, visualization, and exploratory data analysis for gesture detection."""

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# DATA_DIR and TRAIN_DIR are set when CHEEDEH_DATA_DIR is in the environment.
# They are None otherwise — importing this module never raises; individual
# functions raise EnvironmentError when the variable is required but unset.
_data_dir = os.getenv("CHEEDEH_DATA_DIR")
DATA_DIR = Path(_data_dir) if _data_dir else None
TRAIN_DIR = DATA_DIR / "train" if DATA_DIR else None


def _require_train_dir() -> Path:
    """Return TRAIN_DIR, raising EnvironmentError if CHEEDEH_DATA_DIR is not set."""
    d = os.getenv("CHEEDEH_DATA_DIR")
    if d is None:
        raise EnvironmentError(
            "CHEEDEH_DATA_DIR environment variable not set. "
            "Please set it to the path of your data directory, e.g.:\n"
            "  export CHEEDEH_DATA_DIR=/path/to/data"
        )
    return Path(d) / "train"
N_POINTS = 100  # resample all gestures to this many points

CLASSES = ["z", "m", "s", "o", "none"]
CLASS_COLORS = {"z": "tab:blue", "m": "tab:orange", "s": "tab:green", "o": "tab:purple", "none": "tab:red"}


def load_samples(data_dir=None):
    """Load all gesture JSON files. Returns list of (label, data) tuples.

    label: string gesture class (z, m, s, o, none).
    data: list of dicts with at least keys 't', 'x', 'y', 'z'.
    """
    if data_dir is None:
        data_dir = _require_train_dir()
    samples = []
    for path in sorted(data_dir.glob("gesture_*.json")):
        with open(path) as f:
            gesture_recording = json.load(f)
        try:
            label = gesture_recording["gesture_name"]
        except KeyError as e:
            raise ValueError(f"Missing field 'gesture_name' in {path}") from e
        try:
            data = gesture_recording["data"]
        except KeyError as e:
            raise ValueError(f"Missing field 'data' in {path}") from e
        if label not in CLASSES:
            raise ValueError(
                f"Unrecognized label '{label}' in {path}. "
                f"Expected one of {CLASSES}."
            )
        samples.append((label, data))
    return samples


def load_resampled_with_paths(data_dir=None, n_points=N_POINTS, channels=("x", "y", "z")):
    """Load and resample samples, returning file paths alongside labels and data.

    Samples missing any of the requested channels are silently skipped.
    The returned arrays are guaranteed to be aligned: paths[i] is the source
    file for labels[i] and X[i].

    Args:
        data_dir: Path to directory containing gesture JSON files.
        n_points: int — number of points to resample each gesture to.
        channels: sequence of str — field names to load (e.g. ("x","y","z","gx","gy","gz")).

    Returns:
        labels: np.array of shape (n_samples,) — class label per sample.
        X: np.array of shape (n_samples, len(channels), n_points).
        paths: list of Path of length n_samples — source file per sample.
    """
    if data_dir is None:
        data_dir = _require_train_dir()
    labels_out, X_out, paths_out = [], [], []
    for path in sorted(data_dir.glob("gesture_*.json")):
        with open(path) as f:
            gesture_recording = json.load(f)
        label = gesture_recording.get("gesture_name")
        data = gesture_recording.get("data", [])
        if label not in CLASSES or not data:
            continue
        if not all(k in data[0] for k in channels):
            continue
        t = np.array([d["t"] for d in data], dtype=float)
        axes = [np.array([d[k] for d in data], dtype=float) for k in channels]

        _, unique_idx = np.unique(t, return_index=True)
        unique_idx.sort()
        t = t[unique_idx]
        axes = [a[unique_idx] for a in axes]

        if len(t) < 2:
            continue

        t_norm = (t - t[0]) / (t[-1] - t[0]) if t[-1] != t[0] else np.linspace(0, 1, len(t))
        t_new = np.linspace(0, 1, n_points)
        resampled = [interp1d(t_norm, a, kind="linear", fill_value="extrapolate")(t_new) for a in axes]

        labels_out.append(label)
        X_out.append(np.stack(resampled))  # (len(channels), n_points)
        paths_out.append(path)

    return np.array(labels_out), np.array(X_out), paths_out


def load_resampled(data_dir=None, n_points=N_POINTS, channels=("x", "y", "z")):
    """Load and resample samples with arbitrary sensor channels.

    Samples missing any of the requested channels are silently skipped.

    Args:
        data_dir: Path to directory containing gesture JSON files.
        n_points: int — number of points to resample each gesture to.
        channels: sequence of str — field names to load (e.g. ("x","y","z","gx","gy","gz")).

    Returns:
        labels: np.array of shape (n_samples,) — class label per sample.
        X: np.array of shape (n_samples, len(channels), n_points).
    """
    labels, X, _ = load_resampled_with_paths(data_dir, n_points, channels)
    return labels, X


def load_all_training(n_points=N_POINTS, channels=("x", "y", "z")):
    """Load and resample from training directory with arbitrary channels.

    Args:
        n_points: int — resampling resolution.
        channels: sequence of str — field names to load (e.g. ("x","y","z","gx","gy","gz")).

    Returns:
        labels: np.array of shape (n_samples,) — class labels.
        X: np.array of shape (n_samples, len(channels), n_points).
    """
    train_dir = _require_train_dir()
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training directory not found: {train_dir}\n"
            f"Place training data in '{train_dir}'"
        )
    return load_resampled(data_dir=train_dir, n_points=n_points, channels=channels)


def main():
    train_dir = _require_train_dir()
    samples = load_samples(train_dir)
    counts = Counter(s[0] for s in samples)
    print(f"Loaded {len(samples)} samples from {train_dir}: {dict(counts)}")

    labels, X = load_resampled()
    t = np.linspace(0, 1, X.shape[2])

    present_classes = [c for c in CLASSES if c in counts]
    n_classes = len(present_classes)

    # --- Plot each axis per class ---
    axis_names = ["X (lateral)", "Y (vertical)", "Z (forward/back)"]
    fig, axes = plt.subplots(3, n_classes, figsize=(4 * n_classes, 10), sharex=True, sharey="row")
    if n_classes == 1:
        axes = axes[:, np.newaxis]
    fig.suptitle("Resampled Accelerometer Signals by Gesture Class", fontsize=14)

    for ax_idx in range(3):
        for col, cls in enumerate(present_classes):
            mask = labels == cls
            color = CLASS_COLORS.get(cls, "tab:gray")
            ax = axes[ax_idx, col]
            for i in np.where(mask)[0]:
                ax.plot(t, X[i, ax_idx], alpha=0.4, color=color, linewidth=0.8)
            mean = X[mask, ax_idx].mean(axis=0)
            ax.plot(t, mean, color="black", linewidth=2, label="mean")
            ax.set_ylabel(f"{axis_names[ax_idx]} (m/s²)")
            if ax_idx == 0:
                ax.set_title(f"{cls} (n={mask.sum()})")
            if ax_idx == 2:
                ax.set_xlabel("Normalized time")
            ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig("axes_overlay.png", dpi=150)
    print("Saved axes_overlay.png")

    # --- Magnitude profile per class ---
    mag = np.sqrt(np.sum(X**2, axis=1))

    fig, axes_m = plt.subplots(1, n_classes, figsize=(4 * n_classes, 5), sharey=True)
    if n_classes == 1:
        axes_m = [axes_m]
    fig.suptitle("Magnitude Profile by Gesture Class", fontsize=14)

    for col, cls in enumerate(present_classes):
        mask = labels == cls
        color = CLASS_COLORS.get(cls, "tab:gray")
        ax = axes_m[col]
        for i in np.where(mask)[0]:
            ax.plot(t, mag[i], alpha=0.4, color=color, linewidth=0.8)
        mean = mag[mask].mean(axis=0)
        ax.plot(t, mean, color="black", linewidth=2, label="mean")
        ax.set_title(f"{cls} (n={mask.sum()})")
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Magnitude (m/s²)")
        ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("magnitude_overlay.png", dpi=150)
    print("Saved magnitude_overlay.png")

    # --- Summary statistics ---
    print("\n--- Per-axis statistics ---")
    for ax_idx, name in enumerate(axis_names):
        for cls in present_classes:
            mask = labels == cls
            vals = X[mask, ax_idx]
            print(f"  {name} [{cls:>4}]: mean={vals.mean():+.2f}, std={vals.std():.2f}, "
                  f"min={vals.min():+.2f}, max={vals.max():+.2f}")

    print("\nDone. Plots saved as axes_overlay.png and magnitude_overlay.png")


if __name__ == "__main__":
    main()
