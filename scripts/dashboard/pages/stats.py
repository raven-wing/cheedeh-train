from collections import Counter

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import (
    CLASSES, PLOTLY_CLASS_COLORS,
    get_test_dir, require_train_dir,
    cached_load_samples,
)


def page_stats():
    st.title("Dataset Stats")

    train_dir = require_train_dir()
    if train_dir is None:
        return
    test_dir = get_test_dir()

    train_samples = cached_load_samples(str(train_dir))
    test_samples = cached_load_samples(str(test_dir)) if test_dir else []

    test_str = f", {len(test_samples)} test" if test_samples else " (test dir not configured)"
    st.markdown(f"**{len(train_samples)} train sample(s){test_str}**")

    train_counts = Counter(lbl for lbl, _ in train_samples)
    test_counts = Counter(lbl for lbl, _ in test_samples)
    all_classes = [c for c in CLASSES if c in train_counts or c in test_counts]

    st.subheader("Sample counts per class")
    fig_counts = go.Figure()
    fig_counts.add_trace(go.Bar(
        name="Train", x=all_classes,
        y=[train_counts.get(c, 0) for c in all_classes],
        marker_color=[PLOTLY_CLASS_COLORS.get(c, "#888") for c in all_classes],
        text=[str(train_counts.get(c, 0)) for c in all_classes], textposition="outside",
    ))
    if test_counts:
        fig_counts.add_trace(go.Bar(
            name="Test", x=all_classes,
            y=[test_counts.get(c, 0) for c in all_classes],
            marker_color=[PLOTLY_CLASS_COLORS.get(c, "#888") for c in all_classes],
            opacity=0.5,
            text=[str(test_counts.get(c, 0)) for c in all_classes], textposition="outside",
        ))
    fig_counts.update_layout(barmode="group", xaxis_title="Gesture class",
                             yaxis_title="Count", height=320,
                             margin=dict(l=0, r=0, t=10, b=0),
                             legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_counts, use_container_width=True)

    st.subheader("Sensor availability per class (train)")

    def check_sensors(data):
        first = data[0] if data else {}
        return (all(k in first for k in ("gx", "gy", "gz")),
                all(k in first for k in ("grx", "gry", "grz")))

    buckets = {c: {"accel_only": 0, "gyro": 0, "gravity": 0, "all": 0} for c in all_classes}
    for lbl, data in train_samples:
        if lbl not in buckets:
            continue
        has_gyro, has_gravity = check_sensors(data)
        if has_gyro and has_gravity:
            buckets[lbl]["all"] += 1
        elif has_gyro:
            buckets[lbl]["gyro"] += 1
        elif has_gravity:
            buckets[lbl]["gravity"] += 1
        else:
            buckets[lbl]["accel_only"] += 1

    fig_sensor = go.Figure()
    for key, name, color in [
        ("accel_only", "Accel only", "#4C9BE8"),
        ("gyro", "+ Gyro", "#E84C9B"),
        ("gravity", "+ Gravity", "#4CE8C8"),
        ("all", "Accel + Gyro + Gravity", "#F5A623"),
    ]:
        fig_sensor.add_trace(go.Bar(
            name=name, x=all_classes,
            y=[buckets[c][key] for c in all_classes],
            marker_color=color,
        ))
    fig_sensor.update_layout(barmode="stack", xaxis_title="Gesture class",
                             yaxis_title="Count", height=320,
                             margin=dict(l=0, r=0, t=10, b=0),
                             legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_sensor, use_container_width=True)

    st.subheader("Signal length distribution (raw, before resampling)")
    lengths_by_class = {c: [] for c in all_classes}
    for lbl, data in train_samples:
        if lbl in lengths_by_class:
            lengths_by_class[lbl].append(len(data))

    fig_hist = go.Figure()
    for cls in all_classes:
        vals = lengths_by_class.get(cls, [])
        if vals:
            fig_hist.add_trace(go.Histogram(
                x=vals, name=cls, opacity=0.7,
                marker_color=PLOTLY_CLASS_COLORS.get(cls, "#888"), nbinsx=30,
            ))
    fig_hist.update_layout(barmode="overlay", xaxis_title="Raw data points",
                           yaxis_title="Count", height=320,
                           margin=dict(l=0, r=0, t=10, b=0),
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Length statistics per class")
    import pandas as pd
    rows = []
    for cls in all_classes:
        vals = lengths_by_class.get(cls, [])
        if vals:
            rows.append({
                "Class": cls, "Count": len(vals),
                "Min": int(np.min(vals)), "Max": int(np.max(vals)),
                "Mean": f"{np.mean(vals):.1f}", "Std": f"{np.std(vals):.1f}",
            })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
