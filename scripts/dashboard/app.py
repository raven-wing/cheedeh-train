"""Gesture classification dashboard entry point.

Run with:
    make dashboard
    uv run streamlit run scripts/dashboard/app.py
"""

import sys
from pathlib import Path

# Streamlit runs this file as a top-level script, so relative imports don't work.
# Put scripts/ on sys.path so all dashboard.* imports resolve as absolute.
_SCRIPTS_DIR = Path(__file__).parent.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import streamlit as st

from dashboard.shared import DEFAULT_TRAIN_DIR, DEFAULT_TEST_DIR
from dashboard.pages.settings import page_settings
from dashboard.pages.viewer import page_viewer
from dashboard.pages.suspicious import page_suspicious
from dashboard.pages.evaluate import page_evaluate
from dashboard.pages.stats import page_stats
from dashboard.pages.diagnostics import page_diagnostics
from dashboard.pages.train_export import page_train_export


def main():
    st.set_page_config(page_title="Gesture Dashboard", layout="wide")

    if "train_dir" not in st.session_state:
        st.session_state["train_dir"] = DEFAULT_TRAIN_DIR
    if "test_dir" not in st.session_state:
        st.session_state["test_dir"] = DEFAULT_TEST_DIR

    pages = [
        st.Page(page_settings,     title="Settings",           icon=":material/settings:"),
        st.Page(page_viewer,       title="Gesture Viewer",     icon=":material/visibility:"),
        st.Page(page_suspicious,   title="Suspicious Samples", icon=":material/warning:"),
        st.Page(page_evaluate,     title="Evaluate & Experiments", icon=":material/bar_chart:"),
        st.Page(page_stats,        title="Dataset Stats",      icon=":material/analytics:"),
        st.Page(page_diagnostics,  title="Diagnostics",        icon=":material/biotech:"),
        st.Page(page_train_export, title="Train & Export",     icon=":material/rocket_launch:"),
    ]
    st.session_state["_pages"] = {p.title: p for p in pages}
    pg = st.navigation(pages)
    pg.run()


if __name__ == "__main__":
    main()
