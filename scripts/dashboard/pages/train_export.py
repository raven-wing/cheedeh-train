import json

import streamlit as st

from dashboard.shared import (
    BEST_CFG_PATH, DEFAULT_MODEL_CFG, SCRIPTS_DIR,
    require_train_dir, run_script,
)


def page_train_export():
    st.title("Train & Export")

    require_train_dir()

    with st.expander("What are these files and how do I use them?", expanded=False):
        st.markdown(
            "**`gesture_classifier.onnx`** is the trained model in a portable binary format "
            "that bundles the scaler and the SVM — no scikit-learn needed at inference time.\n\n"
            "**`label_map.json`** maps model output indices to class names "
            "(e.g. `{\"0\": \"m\", \"1\": \"none\", ...}`).\n\n"
            "Copy both files into the Android app's `assets/` folder. "
            "The app loads the model via ONNX Runtime, feeds it a 52-element feature vector, "
            "and looks up the predicted class in `label_map.json`."
        )

    # Active config
    cfg = st.session_state.get("model_config", DEFAULT_MODEL_CFG)
    from_best = st.session_state.get("_cfg_from_best", False)

    st.subheader("Active Export Configuration")
    if from_best:
        st.caption("Source: `best_config.json` (applied from Experiments)")
    else:
        st.caption("Source: Settings page defaults — run **Experiments** to tune")
    st.json(cfg)

    onnx_path = SCRIPTS_DIR / "gesture_classifier.onnx"
    label_map_path = SCRIPTS_DIR / "label_map.json"

    if st.button("Train & Export to ONNX", type="primary", key="btn_export"):
        with st.spinner("Training and exporting… (30–60 s)"):
            extra: list[str] = []
            if from_best and BEST_CFG_PATH.exists():
                extra = ["--config", str(BEST_CFG_PATH)]
            else:
                extra = [
                    "--model", cfg.get("model_type", "SVM").lower(),
                    "--kernel", cfg.get("kernel", "rbf"),
                    "--C", str(cfg.get("C", 10.0)),
                    "--n-points", str(cfg.get("n_points", 100)),
                    "--n-estimators", str(cfg.get("n_estimators", 100)),
                    "--max-depth", str(cfg.get("max_depth", 3)),
                ]
            res = run_script(SCRIPTS_DIR / "export_onnx.py", extra_args=extra)
        st.session_state["_export_result"] = res

    result = st.session_state.get("_export_result")
    if result is not None:
        if result["returncode"] == 0:
            st.success("Export successful!")
        else:
            st.error(f"Export failed (exit {result['returncode']})")
        with st.expander("Output log", expanded=(result["returncode"] != 0)):
            st.code(result["output"])

    if onnx_path.exists():
        size_kb = onnx_path.stat().st_size / 1024
        st.markdown(f"**Download model artifacts** (`{size_kb:.0f} KB` ONNX):")
        dl1, dl2 = st.columns(2)
        with dl1:
            with open(onnx_path, "rb") as f:
                st.download_button(
                    f"⬇ gesture_classifier.onnx ({size_kb:.0f} KB)",
                    f,
                    file_name="gesture_classifier.onnx",
                    mime="application/octet-stream",
                    key="dl_onnx",
                )
        if label_map_path.exists():
            with dl2:
                with open(label_map_path) as f:
                    label_content = f.read()
                st.download_button(
                    "⬇ label_map.json",
                    label_content,
                    file_name="label_map.json",
                    mime="application/json",
                    key="dl_labelmap",
                )
