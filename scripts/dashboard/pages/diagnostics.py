import streamlit as st

from dashboard.shared import SCRIPTS_DIR, get_train_dir, require_train_dir, run_script


def page_diagnostics():
    st.title("Diagnostics")

    train_dir = require_train_dir()  # shows warning if unset; diagnostics still usable

    train_dir_args = ["--train-dir", str(train_dir)] if train_dir else []

    diag_configs = [
        ("check_labels",  SCRIPTS_DIR / "find_mislabeled.py",
         "Find potentially mislabeled samples using 5-fold CV. "
         "Prints a list of files where the model consistently predicts a different label."),
        ("debug_cv",      SCRIPTS_DIR / "debug_cv.py",
         "Compare training accuracy vs. CV accuracy. "
         "Large gap = overfitting; low both = underfitting or noisy data."),
        ("check_cluster", SCRIPTS_DIR / "check_temporal_clustering.py",
         "Detect temporal clustering — all gestures of a class recorded in sequence. "
         "Can cause misleadingly low CV scores if folds are not shuffled."),
    ]

    tabs = st.tabs(["Check Labels", "Debug CV", "Check Clustering"])
    for tab, (key, script_path, desc) in zip(tabs, diag_configs):
        with tab:
            st.markdown(desc)
            if st.button("Run", key=f"btn_{key}", type="primary"):
                with st.spinner(f"Running {script_path.name}…"):
                    res = run_script(script_path, extra_args=train_dir_args)
                st.session_state[f"_result_{key}"] = res
            result = st.session_state.get(f"_result_{key}")
            if result is not None:
                if result["returncode"] == 0:
                    st.success("Completed.")
                else:
                    st.error(f"Failed (exit {result['returncode']})")
                st.code(result["output"])
