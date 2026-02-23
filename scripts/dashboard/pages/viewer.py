from pathlib import Path

import streamlit as st

from dashboard.shared import (
    CLASSES,
    _is_reviewed, mark_reviewed, relabel_sample, delete_sample,
    load_all_entries, render_gesture_inline,
    require_train_dir,
)


def page_viewer():
    st.title("Gesture Viewer")

    train_dir = require_train_dir()
    if train_dir is None:
        return

    with st.expander("How to use this viewer", expanded=False):
        st.markdown(
            "Browse all gesture recordings or focus on suspicious / unreviewed ones. "
            "Use **Prev / Next** or the sample index to navigate. "
            "The **3D view** shows the integrated motion trajectory; "
            "the time-series tabs show raw sensor signals per axis.\n\n"
            "- **Mark as OK** — flags the label as verified.\n"
            "- **Relabel** — changes the stored label in the JSON file.\n"
            "- **Delete** — permanently removes the file from disk.\n\n"
            "Tip: set Mode to *Suspicious & unreviewed* and work through samples quickly — "
            "accept the model's prediction, keep the label, or delete bad recordings."
        )

    st.sidebar.header("Viewer Controls")
    mode = st.sidebar.radio(
        "Mode",
        ["All samples", "Suspicious only", "Suspicious & unreviewed"],
    )
    label_filter = st.sidebar.multiselect("Filter by label", CLASSES, default=[])

    if mode in ("Suspicious only", "Suspicious & unreviewed"):
        if "suspicious" not in st.session_state:
            st.info("Run CV detection on the **Suspicious Samples** page first.")
            return
        entries = [
            {"path": e["path"], "true_label": e["true_label"], "pred_label": e["pred_label"]}
            for e in st.session_state["suspicious"]
        ]
        if mode == "Suspicious & unreviewed":
            entries = [e for e in entries if not _is_reviewed(e["path"])]
        if label_filter:
            entries = [e for e in entries if e["true_label"] in label_filter]
        if not entries:
            st.success("No samples match the current filter.")
            return
    else:
        filter_arg = tuple(label_filter) if label_filter else None
        entries = load_all_entries(str(train_dir), label_filter=filter_arg)

    if not entries:
        st.warning("No samples match the current filter.")
        return

    total = len(entries)

    if "viewer_jump_to_path" in st.session_state:
        jump_path = st.session_state.pop("viewer_jump_to_path")
        for i, e in enumerate(entries):
            if e["path"] == jump_path:
                st.session_state.viewer_idx = i
                break

    if "viewer_idx" not in st.session_state:
        st.session_state.viewer_idx = 0
    st.session_state.viewer_idx = max(0, min(st.session_state.viewer_idx, total - 1))

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{total} sample(s)**")

    col_prev, col_next = st.sidebar.columns(2)
    if col_prev.button("Prev"):
        st.session_state.viewer_idx = (st.session_state.viewer_idx - 1) % total
    if col_next.button("Next"):
        st.session_state.viewer_idx = (st.session_state.viewer_idx + 1) % total

    st.session_state.viewer_idx = st.sidebar.number_input(
        "Sample index", min_value=0, max_value=total - 1,
        value=st.session_state.viewer_idx, step=1,
    )

    entry = entries[st.session_state.viewer_idx]
    path = Path(entry["path"])
    true_label = entry["true_label"]
    pred_label = entry.get("pred_label")

    st.sidebar.markdown("---")
    relabel_key = f"_relabeling_{path.name}"
    delete_key = f"_confirm_delete_{path.name}"

    rb_col, del_col = st.sidebar.columns(2)
    if rb_col.button("Relabel", use_container_width=True):
        st.session_state[relabel_key] = True
        st.session_state.pop(delete_key, None)
    if del_col.button("Delete", use_container_width=True):
        st.session_state[delete_key] = True
        st.session_state.pop(relabel_key, None)

    if st.session_state.get(relabel_key):
        current_idx = CLASSES.index(true_label) if true_label in CLASSES else 0
        new_label = st.sidebar.selectbox(
            "New label", CLASSES, index=current_idx, key="viewer_relabel_select"
        )
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Confirm", type="primary"):
            relabel_sample(str(path), new_label)
            st.session_state.pop(relabel_key, None)
            st.rerun()
        if c2.button("Cancel", key="viewer_relabel_cancel"):
            st.session_state.pop(relabel_key, None)
            st.rerun()

    if st.session_state.get(delete_key):
        st.sidebar.warning(f"Delete `{path.name}`?")
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Yes, delete", type="primary"):
            delete_sample(str(path))
            st.session_state.pop(delete_key, None)
            st.session_state.viewer_idx = max(0, st.session_state.viewer_idx - 1)
            st.rerun()
        if c2.button("Cancel", key="viewer_delete_cancel"):
            st.session_state.pop(delete_key, None)
            st.rerun()

    st.sidebar.markdown("---")
    is_rev = _is_reviewed(str(path))
    if is_rev:
        st.sidebar.success("✓ Label reviewed")
        if st.sidebar.button("Unmark reviewed", use_container_width=True):
            mark_reviewed(str(path), False)
            st.rerun()
    else:
        if st.sidebar.button("Mark label as OK", use_container_width=True):
            mark_reviewed(str(path), True)
            st.rerun()

    mismatch = pred_label is not None and pred_label != true_label
    reviewed_badge = "  ✅" if is_rev else ""
    status = f"**Label: `{true_label}`**{reviewed_badge}"
    if pred_label:
        status += f" :red[→ model predicts: `{pred_label}`]" if mismatch else " ✓ model agrees"

    if mismatch and pred_label:
        hdr_col, acc_col = st.columns([6, 1])
        hdr_col.markdown(f"[{st.session_state.viewer_idx + 1}/{total}]  `{path.name}`  —  {status}")
        if acc_col.button(f"Accept `{pred_label}`", type="primary", use_container_width=True):
            relabel_sample(str(path), pred_label)
            st.rerun()
    else:
        st.markdown(f"[{st.session_state.viewer_idx + 1}/{total}]  `{path.name}`  —  {status}")

    render_gesture_inline(str(path), true_label, pred_label)
