"""Shared Streamlit helpers and cached data functions used across all pages."""

import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv

_PKG_DIR = Path(__file__).parent        # scripts/dashboard/
SCRIPTS_DIR = _PKG_DIR.parent           # scripts/
PROJECT_DIR = SCRIPTS_DIR.parent        # project root
BEST_CFG_PATH = PROJECT_DIR / "best_config.json"

for _p in (str(PROJECT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
load_dotenv(PROJECT_DIR / ".env")

from cheedeh_train.data import CLASSES, load_resampled, load_samples

from dashboard.logic import (  # noqa: F401 — re-exported for page convenience
    SENSOR_GROUPS,
    PLOTLY_CLASS_COLORS,
    _load_raw_channels,
    _resample_channels,
    _integrate_trajectory,
    _is_reviewed,
    _mark_reviewed as _mark_reviewed_pure,
    _relabel_sample as _relabel_sample_pure,
    _delete_sample as _delete_sample_pure,
    _load_file,
    make_3d_figure,
    make_timeseries_figure,
    compute_suspicious_core,
)

# ---------------------------------------------------------------------------
# Default directories from environment
# ---------------------------------------------------------------------------

_data_env = os.getenv("CHEEDEH_DATA_DIR", "")
if _data_env:
    _data_path = Path(_data_env)
    DEFAULT_TRAIN_DIR = str(_data_path / "train")
    DEFAULT_TEST_DIR = str(_data_path / "test")
else:
    DEFAULT_TRAIN_DIR = ""
    DEFAULT_TEST_DIR = ""

DEFAULT_MODEL_CFG = {
    "model_type": "svm", "kernel": "rbf", "C": 10.0, "gamma": "scale",
    "n_estimators": 100, "max_depth": 3, "n_points": 100,
    "channels": "accel", "feature_set": "all", "none_rejection": "trained_class",
}


def load_active_config() -> dict:
    """Load config from best_config.json, merged with defaults for any missing keys."""
    cfg = DEFAULT_MODEL_CFG.copy()
    if BEST_CFG_PATH.exists():
        try:
            with open(BEST_CFG_PATH) as f:
                saved = json.load(f)
            if "model_type" in saved:
                if not isinstance(saved["model_type"], str):
                    raise TypeError(f"model_type must be a string, got {type(saved['model_type']).__name__}")
                saved["model_type"] = saved["model_type"].lower()
            cfg.update(saved)
        except Exception as exc:
            warnings.warn(
                f"Could not load {BEST_CFG_PATH.name}: {exc}. Using default config.",
                stacklevel=2,
            )
    return cfg


def save_active_config(cfg: dict) -> None:
    """Write config to best_config.json."""
    with open(BEST_CFG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


# ---------------------------------------------------------------------------
# Directory picker widget
# ---------------------------------------------------------------------------

def dir_picker_widget(label: str, state_key: str, default: str = "") -> str:
    """Button-only directory picker using tkinter native dialog."""
    if state_key not in st.session_state:
        st.session_state[state_key] = default

    current = st.session_state.get(state_key, "") or ""
    p = Path(current) if current else None

    col_lbl, col_btn = st.columns([5, 1])
    with col_lbl:
        st.markdown(f"**{label}**")
        if p and p.is_dir():
            n = len(list(p.glob("gesture_*.json")))
            st.caption(f"`{p}`  —  {n} gesture file{'s' if n != 1 else ''}")
        elif current:
            st.caption(f"`{current}`")
            st.error("Directory not found.")
        else:
            st.caption("*(not selected)*")
    with col_btn:
        st.write("")
        if st.button("Choose…", key=f"__pick_{state_key}", width='stretch'):
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.wm_attributes("-topmost", True)
            initial = current if (p and p.is_dir()) else str(Path.home())
            chosen = filedialog.askdirectory(initialdir=initial, title=label)
            root.destroy()
            if chosen:
                st.session_state[state_key] = chosen
                st.rerun()

    return st.session_state.get(state_key, default)


# ---------------------------------------------------------------------------
# Directory accessors
# ---------------------------------------------------------------------------

def get_train_dir() -> Path | None:
    val = st.session_state.get("train_dir", DEFAULT_TRAIN_DIR)
    if not val:
        return None
    p = Path(val)
    return p if p.exists() else None


def get_test_dir() -> Path | None:
    val = st.session_state.get("test_dir", DEFAULT_TEST_DIR)
    if not val:
        return None
    p = Path(val)
    return p if p.exists() else None


def require_train_dir() -> Path | None:
    train_dir = get_train_dir()
    if train_dir is None:
        st.warning(
            "Train data directory is not set or does not exist. "
            "Please configure it on the **Settings** page."
        )
    return train_dir


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

def run_script(script_path: Path, extra_args: list[str] | None = None) -> dict:
    """Run a script under uv in the project root. Returns {output, returncode}."""
    env = {**os.environ, "MPLBACKEND": "Agg"}
    cmd = ["uv", "run", "python", str(script_path)] + (extra_args or [])
    result = subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(PROJECT_DIR), env=env,
    )
    output = result.stdout
    if result.stderr:
        output += f"\n\n--- stderr ---\n{result.stderr}"
    return {"output": output, "returncode": result.returncode}


# ---------------------------------------------------------------------------
# Cache invalidation and file-mutation wrappers
# ---------------------------------------------------------------------------

def _invalidate_sample_caches(path_str: str):
    load_all_entries.clear()
    compute_suspicious_entries.clear()
    if "suspicious" in st.session_state:
        st.session_state["suspicious"] = [
            e for e in st.session_state["suspicious"] if e["path"] != path_str
        ]


def mark_reviewed(path_str: str, reviewed: bool = True):
    _mark_reviewed_pure(path_str, reviewed)
    if reviewed:
        _invalidate_sample_caches(path_str)


def relabel_sample(path_str: str, new_label: str):
    _relabel_sample_pure(path_str, new_label,
                         on_mutate=lambda: _invalidate_sample_caches(path_str))


def delete_sample(path_str: str):
    _delete_sample_pure(path_str, on_mutate=lambda: _invalidate_sample_caches(path_str))


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_all_entries(train_dir_str: str, label_filter=None):
    train_dir = Path(train_dir_str)
    entries = []
    for path in sorted(train_dir.glob("gesture_*.json")):
        with open(path) as f:
            rec = json.load(f)
        label = rec.get("gesture_name", "?")
        if label_filter and label not in label_filter:
            continue
        entries.append({"path": str(path), "true_label": label, "pred_label": None})
    return entries


@st.cache_data(show_spinner="Running cross-validation to detect suspicious samples...")
def compute_suspicious_entries(train_dir_str: str):
    return compute_suspicious_core(train_dir_str)


@st.cache_data(show_spinner="Loading data...")
def cached_load_resampled(data_dir_str: str, n_points: int = 100):
    return load_resampled(data_dir=Path(data_dir_str), n_points=n_points)


@st.cache_data(show_spinner="Loading samples metadata...")
def cached_load_samples(data_dir_str: str):
    return load_samples(data_dir=Path(data_dir_str))


# ---------------------------------------------------------------------------
# Gesture inline renderer
# ---------------------------------------------------------------------------

def render_gesture_inline(path_str: str, true_label: str, pred_label: str | None = None):
    import plotly.graph_objects as go
    path = Path(path_str)
    _, data = _load_file(path)
    if len(data) < 2:
        st.warning("Not enough data points in this sample.")
        return

    channels = _resample_channels(data)
    raw_channels = _load_raw_channels(data)
    available_groups = [
        (name, axes, unit)
        for name, axes, unit in SENSOR_GROUPS
        if any(k in channels for k, _, _ in axes)
    ]
    if not available_groups:
        st.warning("No sensor data available.")
        return

    trajectory = _integrate_trajectory(data)

    col_3d, col_ts = st.columns(2)
    with col_3d:
        if all(k in channels for k in ("x", "y", "z")):
            st.plotly_chart(
                make_3d_figure(channels["x"], channels["y"], channels["z"],
                               trajectory=trajectory),
                width='stretch',
            )
        else:
            st.info("Accelerometer (x/y/z) data required for 3D view.")
    with col_ts:
        tabs = st.tabs([name for name, _, _ in available_groups])
        for tab, (name, axes, unit) in zip(tabs, available_groups):
            with tab:
                n_pts = len(next(iter(channels.values())))
                st.plotly_chart(
                    make_timeseries_figure(channels, raw_channels, axes, unit, n_points=n_pts),
                    width='stretch',
                )
