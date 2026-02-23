"""Interactive 3D gesture viewer — Streamlit + Plotly.

Run with:
    make view
    make view-suspicious   # (opens in browser, mode selectable in sidebar)
"""

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv()

from cheedeh_train.data import TRAIN_DIR, CLASSES, CLASS_COLORS, load_all_training
from cheedeh_train.classify import MLClassifier

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

SENSOR_GROUPS = [
    ("Accelerometer", [("x", "X", "#4C9BE8"), ("y", "Y", "#F5A623"), ("z", "Z", "#4CAF50")], "m/s²"),
    ("Gyroscope",     [("gx", "X", "#E84C9B"), ("gy", "Y", "#A623F5"), ("gz", "Z", "#F54C4C")], "rad/s"),
    ("Gravity",       [("grx", "X", "#4CE8C8"), ("gry", "Y", "#E8C84C"), ("grz", "Z", "#C84CE8")], "m/s²"),
]


def _resample(data, n_points=100):
    """Resample all available sensor channels to n_points. Returns dict of channel→array."""
    from scipy.interpolate import interp1d

    t = np.array([d["t"] for d in data], dtype=float)
    _, idx = np.unique(t, return_index=True)
    t = t[idx]

    if len(t) < 2:
        return {}

    t_norm = (t - t[0]) / (t[-1] - t[0]) if t[-1] != t[0] else np.linspace(0, 1, len(t))
    t_new = np.linspace(0, 1, n_points)

    all_keys = ["x", "y", "z", "gx", "gy", "gz", "grx", "gry", "grz"]
    result = {}
    for key in all_keys:
        if key in data[0]:
            vals = np.array([d[key] for d in data], dtype=float)[idx]
            result[key] = interp1d(t_norm, vals, kind="linear", fill_value="extrapolate")(t_new)
    return result


def _load_file(path):
    with open(path) as f:
        rec = json.load(f)
    return rec.get("gesture_name", "?"), rec.get("data", [])


@st.cache_data
def load_all_entries(label_filter=None):
    entries = []
    for path in sorted(TRAIN_DIR.glob("gesture_*.json")):
        with open(path) as f:
            rec = json.load(f)
        label = rec.get("gesture_name", "?")
        if label_filter and label not in label_filter:
            continue
        entries.append({"path": str(path), "true_label": label, "pred_label": None})
    return entries


@st.cache_data
def get_suspicious_entries():
    y_train, X_train = load_all_training()
    from sklearn.model_selection import StratifiedKFold
    clf = MLClassifier(model_type="svm", kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")

    from cheedeh_train.features import extract_multichannel
    X_feat = extract_multichannel(X_train)

    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced"))])

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.empty(len(y_train), dtype=object)
    for train_idx, val_idx in kf.split(X_feat, y_train):
        pipeline.fit(X_feat[train_idx], y_train[train_idx])
        y_pred[val_idx] = pipeline.predict(X_feat[val_idx])

    files = sorted(TRAIN_DIR.glob("gesture_*.json"))
    entries = []
    for i, path in enumerate(files):
        if i < len(y_train) and y_pred[i] != y_train[i]:
            entries.append({"path": str(path), "true_label": y_train[i], "pred_label": y_pred[i]})
    return entries


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def make_3d_figure(x, y, z):
    n = len(x)
    t_vals = np.linspace(0, 1, n)
    fig = go.Figure()

    # Path line colored by time (early = dark purple, late = bright yellow)
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z,
        mode="lines",
        line=dict(color=t_vals, colorscale="Plasma", width=5,
                  colorbar=dict(title="Time", tickvals=[0, 1], ticktext=["start", "end"],
                                len=0.5, x=1.0)),
        showlegend=False,
        hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
    ))
    # Start marker (green)
    fig.add_trace(go.Scatter3d(
        x=[x[0]], y=[y[0]], z=[z[0]],
        mode="markers+text",
        marker=dict(color="lime", size=7, symbol="circle"),
        text=["start"], textposition="top center",
        showlegend=False,
    ))
    # End marker (red)
    fig.add_trace(go.Scatter3d(
        x=[x[-1]], y=[y[-1]], z=[z[-1]],
        mode="markers+text",
        marker=dict(color="red", size=7, symbol="circle"),
        text=["end"], textposition="top center",
        showlegend=False,
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis_title="X (lateral)",
            yaxis_title="Y (vertical)",
            zaxis_title="Z (forward)",
        ),
        height=450,
    )
    return fig


def make_timeseries_figure(channels, group_name, axes, unit):
    """Render 3-row time-series subplot for one sensor group."""
    t = np.linspace(0, 1, 100)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for row, (key, axis_label, color) in enumerate(axes, start=1):
        vals = channels.get(key)
        if vals is not None:
            fig.add_trace(
                go.Scatter(x=t, y=vals, mode="lines", line=dict(color=color, width=1.5), name=axis_label),
                row=row, col=1,
            )
            fig.add_hline(y=0, line=dict(color="gray", width=0.5, dash="dash"), row=row, col=1)
        fig.update_yaxes(title_text=f"{axis_label} ({unit})", row=row, col=1)
    fig.update_xaxes(title_text="Normalized time", row=3, col=1)
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0), height=350)
    return fig


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Gesture Viewer", layout="wide")

    if not TRAIN_DIR.exists():
        st.error(f"Data directory not found: `{TRAIN_DIR}`\n\nSet `CHEEDEH_DATA_DIR` in your `.env` file.")
        return

    # --- Sidebar ---
    st.sidebar.title("Gesture Viewer")
    mode = st.sidebar.radio("Mode", ["All samples", "Suspicious only"])
    label_filter = st.sidebar.multiselect("Filter by label", CLASSES, default=[])

    # Load entries
    if mode == "Suspicious only":
        with st.spinner("Running cross-validation to find suspicious samples..."):
            entries = get_suspicious_entries()
        if not entries:
            st.success("No suspicious samples found — your labels look clean!")
            return
    else:
        entries = load_all_entries(label_filter if label_filter else None)

    if not entries:
        st.warning("No samples match the current filter.")
        return

    total = len(entries)

    # Navigation state
    if "idx" not in st.session_state:
        st.session_state.idx = 0
    st.session_state.idx = max(0, min(st.session_state.idx, total - 1))

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{total} sample(s)**")

    col_prev, col_next = st.sidebar.columns(2)
    if col_prev.button("← Prev"):
        st.session_state.idx = (st.session_state.idx - 1) % total
    if col_next.button("Next →"):
        st.session_state.idx = (st.session_state.idx + 1) % total

    st.session_state.idx = st.sidebar.number_input(
        "Sample index", min_value=0, max_value=total - 1,
        value=st.session_state.idx, step=1,
    )

    # --- Load current sample ---
    entry = entries[st.session_state.idx]
    path = Path(entry["path"])
    true_label = entry["true_label"]
    pred_label = entry["pred_label"]

    _, data = _load_file(path)

    # --- Header ---
    mismatch = pred_label is not None and pred_label != true_label
    status = f"**Label: `{true_label}`**"
    if pred_label:
        if mismatch:
            status += f" :red[→ model predicts: `{pred_label}`]"
        else:
            status += " ✓ model agrees"
    st.markdown(f"[{st.session_state.idx + 1}/{total}]  `{path.name}`  —  {status}")

    if len(data) < 2:
        st.warning("Not enough data points in this sample.")
        return

    channels = _resample(data)

    # --- Charts ---
    available_groups = [
        (name, axes, unit)
        for name, axes, unit in SENSOR_GROUPS
        if any(k in channels for k, _, _ in axes)
    ]
    tab_names = [name for name, _, _ in available_groups]

    col_3d, col_ts = st.columns(2)
    with col_3d:
        st.plotly_chart(make_3d_figure(channels["x"], channels["y"], channels["z"]), use_container_width=True)
    with col_ts:
        tabs = st.tabs(tab_names)
        for tab, (name, axes, unit) in zip(tabs, available_groups):
            with tab:
                st.plotly_chart(make_timeseries_figure(channels, name, axes, unit), use_container_width=True)


if __name__ == "__main__":
    main()
