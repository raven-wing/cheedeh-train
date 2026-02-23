from collections import Counter
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import (
    CLASSES, PLOTLY_CLASS_COLORS,
    _is_reviewed, mark_reviewed, relabel_sample, delete_sample,
    compute_suspicious_entries,
    require_train_dir, render_gesture_inline,
)


def page_suspicious():
    st.title("Suspicious Samples")
    st.markdown(
        "Uses 5-fold stratified CV with SVM (rbf, C=10) to identify potentially mislabeled samples."
    )

    with st.expander("What does this mean and what should I do?", expanded=False):
        st.markdown(
            "Cross-validation trains the model on 4 folds and checks predictions on the 5th. "
            "A sample is **flagged** when the model consistently predicts a different class — "
            "usually meaning the recording looks more like another gesture.\n\n"
            "**For each flagged sample:**\n"
            "- **Accept predicted label** — rename the sample to what the model says.\n"
            "- **Mark as OK** — the original label is correct; the gesture is just ambiguous.\n"
            "- **Delete** — the recording is too noisy or too short to be useful.\n\n"
            "Aim for ≤ 5 % flagged samples."
        )

    train_dir = require_train_dir()
    if train_dir is None:
        return

    if st.button("Run CV detection", type="primary"):
        st.session_state.pop("suspicious", None)
        compute_suspicious_entries.clear()

    if "suspicious" not in st.session_state:
        try:
            entries, y_train, y_pred = compute_suspicious_entries(str(train_dir))
            st.session_state["suspicious"] = entries
            st.session_state["suspicious_y_train"] = y_train
        except Exception as exc:
            st.error(f"CV detection failed: {exc}")
            import traceback; st.code(traceback.format_exc())
            return

    entries = st.session_state.get("suspicious", [])
    y_train = st.session_state.get("suspicious_y_train")

    if y_train is not None:
        n_total, n_flagged = len(y_train), len(entries)
        pct = n_flagged / n_total * 100 if n_total > 0 else 0
        st.info(f"{n_flagged} sample(s) flagged ({pct:.1f}%) out of {n_total} training samples.")

    if not entries:
        st.success("No suspicious samples found — your labels look clean!")
        return

    st.subheader("Per-class breakdown")
    true_counts = Counter(e["true_label"] for e in entries)
    classes_present = [c for c in CLASSES if c in true_counts]
    fig_bar = go.Figure(go.Bar(
        x=classes_present,
        y=[true_counts[c] for c in classes_present],
        marker_color=[PLOTLY_CLASS_COLORS.get(c, "#888") for c in classes_present],
        text=[str(true_counts[c]) for c in classes_present],
        textposition="outside",
    ))
    fig_bar.update_layout(xaxis_title="True label", yaxis_title="Flagged samples",
                          height=280, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Flagged samples")
    import pandas as pd
    df = pd.DataFrame([
        {
            "filename": e["filename"],
            "true_label": e["true_label"],
            "pred_label": e["pred_label"],
            "reviewed": _is_reviewed(e["path"]),
        }
        for e in entries
    ])
    event = st.dataframe(df, use_container_width=True, selection_mode="single-row",
                         on_select="rerun", key="suspicious_table")
    selected_rows = event.selection.get("rows", [])
    if not selected_rows:
        return

    e = entries[selected_rows[0]]
    st.divider()

    col_title, col_view, col_ok, col_rel, col_del = st.columns([3, 1, 1, 1, 1])
    is_rev = _is_reviewed(e["path"])
    rev_badge = "  ✅" if is_rev else ""
    col_title.subheader(f"`{e['filename']}`{rev_badge}")
    pred_c, acc_c = col_title.columns([3, 1])
    pred_c.markdown(
        f"True: **`{e['true_label']}`** — Model predicted: :red[**`{e['pred_label']}`**]"
    )
    if acc_c.button(f"Accept `{e['pred_label']}`", type="primary",
                    key="susp_accept", use_container_width=True):
        relabel_sample(e["path"], e["pred_label"])
        st.rerun()

    pages = st.session_state.get("_pages", {})
    if col_view.button("View in Gesture Viewer", type="primary", use_container_width=True):
        st.session_state["viewer_jump_to_path"] = e["path"]
        if "Gesture Viewer" in pages:
            st.switch_page(pages["Gesture Viewer"])

    ok_label = "✅ Reviewed" if is_rev else "Mark as OK ✓"
    if col_ok.button(ok_label, use_container_width=True):
        mark_reviewed(e["path"], not is_rev)
        st.rerun()
    if col_rel.button("Relabel", use_container_width=True):
        st.session_state["_susp_relabeling"] = e["path"]
        st.session_state.pop("_susp_confirm_delete", None)
    if col_del.button("Delete", use_container_width=True):
        st.session_state["_susp_confirm_delete"] = e["path"]
        st.session_state.pop("_susp_relabeling", None)

    if st.session_state.get("_susp_relabeling") == e["path"]:
        current_idx = CLASSES.index(e["true_label"]) if e["true_label"] in CLASSES else 0
        new_label = st.selectbox("New label", CLASSES, index=current_idx, key="susp_relabel_select")
        cy, cn = st.columns(2)
        if cy.button("Confirm relabel", type="primary", key="susp_rel_yes"):
            relabel_sample(e["path"], new_label)
            st.session_state.pop("_susp_relabeling", None)
            st.rerun()
        if cn.button("Cancel", key="susp_rel_no"):
            st.session_state.pop("_susp_relabeling", None)
            st.rerun()
    elif st.session_state.get("_susp_confirm_delete") == e["path"]:
        st.warning(f"Delete `{e['filename']}`? This cannot be undone.")
        cy, cn = st.columns(2)
        if cy.button("Yes, delete", type="primary", key="susp_del_yes"):
            delete_sample(e["path"])
            st.session_state.pop("_susp_confirm_delete", None)
            st.rerun()
        if cn.button("Cancel", key="susp_del_no"):
            st.session_state.pop("_susp_confirm_delete", None)
            st.rerun()
    else:
        render_gesture_inline(e["path"], e["true_label"], e["pred_label"])
