"""Pure-logic helpers for the gesture dashboard.

No Streamlit dependency — everything here is plain Python: data processing,
file I/O, Plotly figure builders, and ML computation.
All Streamlit-specific code lives in dashboard.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import interp1d

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cheedeh_train.data import CLASSES, load_resampled
from cheedeh_train.features import extract_multichannel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SENSOR_GROUPS = [
    ("Accelerometer", [("x", "X", "#4C9BE8"), ("y", "Y", "#F5A623"), ("z", "Z", "#4CAF50")], "m/s²"),
    ("Gyroscope",     [("gx", "X", "#E84C9B"), ("gy", "Y", "#A623F5"), ("gz", "Z", "#F54C4C")], "rad/s"),
    ("Gravity",       [("grx", "X", "#4CE8C8"), ("gry", "Y", "#E8C84C"), ("grz", "Z", "#C84CE8")], "m/s²"),
]

PLOTLY_CLASS_COLORS = {
    "z": "#1f77b4",
    "m": "#ff7f0e",
    "s": "#2ca02c",
    "o": "#9467bd",
    "none": "#d62728",
}


# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------

def _load_raw_channels(data):
    """Extract raw (pre-resample) sensor channels. Returns dict of channel -> (t_norm, values)."""
    t = np.array([d["t"] for d in data], dtype=float)
    _, idx = np.unique(t, return_index=True)
    t = t[idx]
    if len(t) < 2:
        return {}
    t_norm = (t - t[0]) / (t[-1] - t[0])
    all_keys = ["x", "y", "z", "gx", "gy", "gz", "grx", "gry", "grz"]
    result = {}
    for key in all_keys:
        if key in data[0]:
            vals = np.array([d[key] for d in data], dtype=float)[idx]
            result[key] = (t_norm, vals)
    return result


def _resample_channels(data, n_points=100):
    """Resample all available sensor channels to n_points. Returns dict of channel -> array."""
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


def _integrate_trajectory(data):
    """Compute 3D position trajectory from IMU data.

    Pipeline:
    1. Rotate device-frame acceleration to world frame using rotation quaternion.
    2. Gravity bias correction: use gravity sensor to remove residual gravity that
       leaked into linear acceleration (main cause of vertical drift).
    3. Gyroscope magnitude trimming: strip at-rest padding before/after gesture.
    4. Trapezoidal double-integrate: accel → velocity → position.
    5. ZUPT (zero-velocity update): linear velocity detrend assuming start/end at rest.
       NOTE: position drift closure is intentionally NOT applied — gestures like Z, M, S
       start and end at different positions.
    6. Gravity alignment: rotate trajectory so gravity points along -Y (up = +Y).

    Returns (px, py, pz) arrays or None if quaternion data is not available.
    """
    if not data or "qx" not in data[0]:
        return None

    t = np.array([d["t"] for d in data], dtype=float) / 1000.0  # ms → s
    ax = np.array([d["x"] for d in data], dtype=float)
    ay = np.array([d["y"] for d in data], dtype=float)
    az = np.array([d["z"] for d in data], dtype=float)
    qx = np.array([d["qx"] for d in data], dtype=float)
    qy = np.array([d["qy"] for d in data], dtype=float)
    qz = np.array([d["qz"] for d in data], dtype=float)
    qw = np.array([d["qw"] for d in data], dtype=float)

    def _rot(qx, qy, qz, qw, vx, vy, vz):
        """Rotate vectors from device frame to world frame using quaternion R."""
        rx = (1-2*(qy**2+qz**2))*vx + 2*(qx*qy-qw*qz)*vy + 2*(qx*qz+qw*qy)*vz
        ry = 2*(qx*qy+qw*qz)*vx     + (1-2*(qx**2+qz**2))*vy + 2*(qy*qz-qw*qx)*vz
        rz = 2*(qx*qz-qw*qy)*vx     + 2*(qy*qz+qw*qx)*vy     + (1-2*(qx**2+qy**2))*vz
        return rx, ry, rz

    # --- Step 1: Rotate accel to world frame ---
    wx, wy, wz = _rot(qx, qy, qz, qw, ax, ay, az)

    # --- Step 2: Gravity bias correction (gyroscope + gravity sensors) ---
    # TYPE_LINEAR_ACCELERATION removes gravity internally, but small quaternion
    # errors leave a residual gravity component causing quadratic position drift.
    # The gravity sensor gives us the exact gravity vector; rotating it to world
    # frame reveals the bias: world-frame gravity should be constant = (0,-g,0).
    # Any deviation is the residual acceleration bias we subtract.
    grx_all = gry_all = grz_all = None
    if "grx" in data[0]:
        grx_raw = np.array([d["grx"] for d in data], dtype=float)
        gry_raw = np.array([d["gry"] for d in data], dtype=float)
        grz_raw = np.array([d["grz"] for d in data], dtype=float)
        gwx, gwy, gwz = _rot(qx, qy, qz, qw, grx_raw, gry_raw, grz_raw)
        # Expected world-frame gravity: same magnitude, pointing straight down (-Y)
        g_mag = np.sqrt(gwx**2 + gwy**2 + gwz**2).mean()
        expected_gx, expected_gy, expected_gz = 0.0, -g_mag, 0.0
        # Subtract the mean residual bias from world-frame acceleration
        wx -= (gwx.mean() - expected_gx)
        wy -= (gwy.mean() - expected_gy)
        wz -= (gwz.mean() - expected_gz)
        grx_all, gry_all, grz_all = grx_raw, gry_raw, grz_raw

    # --- Step 3: Gyroscope trimming — strip at-rest padding ---
    if "gx" in data[0]:
        gx_raw = np.array([d["gx"] for d in data], dtype=float)
        gy_raw = np.array([d["gy"] for d in data], dtype=float)
        gz_raw = np.array([d["gz"] for d in data], dtype=float)
        gyro_mag = np.sqrt(gx_raw**2 + gy_raw**2 + gz_raw**2)
        threshold = max(0.15, gyro_mag.max() * 0.05)
        active = np.where(gyro_mag > threshold)[0]
        if len(active) >= 4:
            s = max(0, active[0] - 2)
            e = min(len(t) - 1, active[-1] + 2)
            sl = slice(s, e + 1)
            t = t[sl]; wx = wx[sl]; wy = wy[sl]; wz = wz[sl]
            qx = qx[sl]; qy = qy[sl]; qz = qz[sl]; qw = qw[sl]
            if grx_all is not None:
                grx_all = grx_all[sl]; gry_all = gry_all[sl]; grz_all = grz_all[sl]

    n = len(t)
    ramp = np.linspace(0, 1, n)

    # --- Step 4: Trapezoidal double-integrate ---
    vx = np.zeros(n); vy = np.zeros(n); vz = np.zeros(n)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        vx[i] = vx[i-1] + 0.5*(wx[i-1]+wx[i])*dt
        vy[i] = vy[i-1] + 0.5*(wy[i-1]+wy[i])*dt
        vz[i] = vz[i-1] + 0.5*(wz[i-1]+wz[i])*dt

    # --- Step 5: ZUPT — velocity-only detrend ---
    # Gesture starts and ends at rest → final velocity = 0.
    # Subtracting a linear ramp enforces this without assuming position closure.
    vx -= ramp * vx[-1]
    vy -= ramp * vy[-1]
    vz -= ramp * vz[-1]

    px = np.zeros(n); py = np.zeros(n); pz = np.zeros(n)
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        px[i] = px[i-1] + 0.5*(vx[i-1]+vx[i])*dt
        py[i] = py[i-1] + 0.5*(vy[i-1]+vy[i])*dt
        pz[i] = pz[i-1] + 0.5*(vz[i-1]+vz[i])*dt

    # --- Step 6: Gravity alignment ---
    # Rotate so world-frame gravity aligns with -Y (up = +Y), making the
    # trajectory orientation consistent regardless of phone tilt.
    if grx_all is not None:
        gwx, gwy, gwz = _rot(qx, qy, qz, qw, grx_all, gry_all, grz_all)
        g_mean = np.array([gwx.mean(), gwy.mean(), gwz.mean()])
        g_norm = np.linalg.norm(g_mean)
        if g_norm > 1.0:
            g_dir = g_mean / g_norm
            target = np.array([0.0, -1.0, 0.0])
            v_cross = np.cross(g_dir, target)
            s = np.linalg.norm(v_cross)
            c = np.dot(g_dir, target)
            if s > 1e-6:
                K = np.array([[0, -v_cross[2], v_cross[1]],
                              [v_cross[2], 0, -v_cross[0]],
                              [-v_cross[1], v_cross[0], 0]])
                R_align = np.eye(3) + K + K @ K * ((1 - c) / s**2)
                pts = R_align @ np.stack([px, py, pz])
                px, py, pz = pts[0], pts[1], pts[2]

    # Swap X and Z: Z-axis (forward/depth) carries the primary lateral gesture
    # motion in the world frame after rotation; swapping makes Z gestures display
    # correctly (confirmed by user inspection).
    # Negate lateral and vertical to correct 180° rotation around depth axis
    # (otherwise the gesture appears upside-down and left-right mirrored).
    return -pz, -py, px


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def _is_reviewed(path_str: str) -> bool:
    try:
        with open(path_str) as f:
            return bool(json.load(f).get("reviewed", False))
    except Exception:
        return False


def _mark_reviewed(path_str: str, reviewed: bool = True) -> None:
    """Write the 'reviewed' field to the JSON file."""
    path = Path(path_str)
    with open(path) as f:
        rec = json.load(f)
    rec["reviewed"] = reviewed
    with open(path, "w") as f:
        json.dump(rec, f)


def _relabel_sample(path_str: str, new_label: str, on_mutate=None) -> None:
    """Update gesture_name in JSON and rename file to match the new label.

    ``on_mutate`` is called after the mutation (use it to clear Streamlit caches).
    """
    path = Path(path_str)
    with open(path) as f:
        rec = json.load(f)
    old_label = rec.get("gesture_name", "")
    rec["gesture_name"] = new_label
    with open(path, "w") as f:
        json.dump(rec, f)
    prefix = f"gesture_{old_label}_"
    if path.name.startswith(prefix):
        new_path = path.parent / f"gesture_{new_label}_{path.name[len(prefix):]}"
        path.rename(new_path)
    if on_mutate is not None:
        on_mutate()


def _delete_sample(path_str: str, on_mutate=None) -> None:
    """Delete a sample file.

    ``on_mutate`` is called after deletion (use it to clear Streamlit caches).
    """
    try:
        Path(path_str).unlink(missing_ok=True)
    except OSError:
        pass
    if on_mutate is not None:
        on_mutate()


def _load_file(path):
    with open(path) as f:
        rec = json.load(f)
    return rec.get("gesture_name", "?"), rec.get("data", [])


# ---------------------------------------------------------------------------
# Plotly figure builders
# ---------------------------------------------------------------------------

def make_3d_figure(x, y, z, trajectory=None):
    """3D plot. If trajectory=(px,py,pz) world-frame position is given, show that
    as the primary path. Raw accelerometer is shown as a faint secondary trace."""
    n = len(x)
    t_vals = np.linspace(0, 1, n)
    fig = go.Figure()

    if trajectory is not None:
        px, py, pz = trajectory
        nt = len(px)
        t_traj = np.linspace(0, 1, nt)

        fig.add_trace(go.Scatter3d(
            x=px, y=py, z=pz,
            mode="lines",
            line=dict(color=t_traj, colorscale="Plasma", width=5,
                      colorbar=dict(title="Time", tickvals=[0, 1], ticktext=["start", "end"],
                                    len=0.5, x=1.0)),
            showlegend=False,
            hovertemplate="px=%{x:.3f}<br>py=%{y:.3f}<br>pz=%{z:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter3d(
            x=[px[0]], y=[py[0]], z=[pz[0]],
            mode="markers+text", marker=dict(color="lime", size=7),
            text=["start"], textposition="top center", showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[px[-1]], y=[py[-1]], z=[pz[-1]],
            mode="markers+text", marker=dict(color="red", size=7),
            text=["end"], textposition="top center", showlegend=False,
        ))
        fig.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            title=dict(text="Position trajectory (double-integrated world-frame accel)", font_size=12),
            scene=dict(
                xaxis_title="Lateral (m)",
                yaxis_title="Vertical (m)",
                zaxis_title="Depth (m)",
                camera=dict(
                    eye=dict(x=0, y=0, z=2.5),
                    up=dict(x=0, y=1, z=0),
                ),
            ),
            height=450,
        )
    else:
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode="lines",
            line=dict(color=t_vals, colorscale="Plasma", width=5,
                      colorbar=dict(title="Time", tickvals=[0, 1], ticktext=["start", "end"],
                                    len=0.5, x=1.0)),
            showlegend=False,
            hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<br>z=%{z:.2f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter3d(
            x=[x[0]], y=[y[0]], z=[z[0]],
            mode="markers+text", marker=dict(color="lime", size=7),
            text=["start"], textposition="top center", showlegend=False,
        ))
        fig.add_trace(go.Scatter3d(
            x=[x[-1]], y=[y[-1]], z=[z[-1]],
            mode="markers+text", marker=dict(color="red", size=7),
            text=["end"], textposition="top center", showlegend=False,
        ))
        fig.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            title=dict(text="Raw accelerometer (no quaternion data)", font_size=12),
            scene=dict(xaxis_title="Lateral (m/s²)", yaxis_title="Vertical (m/s²)", zaxis_title="Depth (m/s²)"),
            height=450,
        )
    return fig


def make_timeseries_figure(channels, raw_channels, axes, unit, n_points=100):
    """3-row time-series subplot with resampled line + raw scatter overlay."""
    t_resampled = np.linspace(0, 1, n_points)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for row, (key, axis_label, color) in enumerate(axes, start=1):
        raw = raw_channels.get(key)
        if raw is not None:
            t_raw, vals_raw = raw
            fig.add_trace(
                go.Scatter(
                    x=t_raw, y=vals_raw, mode="markers",
                    marker=dict(size=3, color=color, opacity=0.35),
                    name=f"{axis_label} raw", showlegend=False,
                ),
                row=row, col=1,
            )
        vals = channels.get(key)
        if vals is not None:
            fig.add_trace(
                go.Scatter(
                    x=t_resampled, y=vals, mode="lines",
                    line=dict(color=color, width=1.5),
                    name=axis_label, showlegend=False,
                ),
                row=row, col=1,
            )
            fig.add_hline(y=0, line=dict(color="gray", width=0.5, dash="dash"), row=row, col=1)
        fig.update_yaxes(title_text=f"{axis_label} ({unit})", row=row, col=1)
    fig.update_xaxes(title_text="Normalized time", row=3, col=1)
    fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=10, b=0), height=350)
    return fig


# ---------------------------------------------------------------------------
# CV / ML computation
# ---------------------------------------------------------------------------

def compute_suspicious_core(train_dir_str: str):
    """5-fold stratified CV to detect potentially mislabeled samples.

    Returns (entries, y_train, y_pred) — same shape as the old
    ``compute_suspicious_entries`` cache function.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline

    train_dir = Path(train_dir_str)
    y_train, X_train = load_resampled(data_dir=train_dir)
    X_feat = extract_multichannel(X_train)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")),
    ])

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred = np.empty(len(y_train), dtype=object)
    for train_idx, val_idx in kf.split(X_feat, y_train):
        pipeline.fit(X_feat[train_idx], y_train[train_idx])
        y_pred[val_idx] = pipeline.predict(X_feat[val_idx])

    filenames = []
    for path in sorted(train_dir.glob("gesture_*.json")):
        try:
            with open(path) as f:
                rec = json.load(f)
            label = rec.get("gesture_name")
            data = rec.get("data", [])
            if label in CLASSES and len(data) > 0 and all(k in data[0] for k in ("x", "y", "z")):
                filenames.append(str(path))
        except Exception:
            continue

    entries = []
    for i, fpath in enumerate(filenames):
        if i < len(y_train) and y_pred[i] != y_train[i]:
            entries.append({
                "path": fpath,
                "filename": Path(fpath).name,
                "true_label": y_train[i],
                "pred_label": y_pred[i],
            })
    return entries, y_train, y_pred
