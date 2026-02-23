import streamlit as st

from dashboard.shared import (
    CLASSES, DEFAULT_TRAIN_DIR, DEFAULT_TEST_DIR, BEST_CFG_PATH,
    dir_picker_widget,
    load_active_config, save_active_config,
    cached_load_resampled, cached_load_samples,
)


def page_settings():
    st.title("Settings")

    st.info(
        "Set your **train** and **test** data directories below, then save. "
        "The train directory is used for model training and CV detection; "
        "the test directory is held-out data used only for evaluation. "
        "**n_points** controls how many time steps each gesture is resampled to — "
        "higher values preserve more detail but may overfit; 100 is a good default."
    )

    st.subheader("Data Directories")

    if "train_dir_picker" not in st.session_state:
        st.session_state["train_dir_picker"] = st.session_state.get("train_dir", DEFAULT_TRAIN_DIR)
    if "test_dir_picker" not in st.session_state:
        st.session_state["test_dir_picker"] = st.session_state.get("test_dir", DEFAULT_TEST_DIR)

    train_input = dir_picker_widget("Train data directory", "train_dir_picker")
    test_input = dir_picker_widget("Test data directory", "test_dir_picker")

    if st.button("Save directories", type="primary"):
        st.session_state["train_dir"] = train_input
        st.session_state["test_dir"] = test_input
        st.session_state.pop("suspicious", None)
        st.session_state.pop("eval_results", None)
        cached_load_resampled.clear()
        cached_load_samples.clear()
        st.success("Directories saved.")

    st.divider()

    # -----------------------------------------------------------------------
    # Model configuration — reads/writes best_config.json
    # -----------------------------------------------------------------------
    st.subheader("Model Configuration")

    cfg_source = f"from `{BEST_CFG_PATH}`" if BEST_CFG_PATH.exists() else "defaults (no `best_config.json` yet)"
    st.caption(
        f"Loaded {cfg_source}. "
        "Run **Experiments** on the Evaluate page to auto-tune these values, "
        "or edit them manually here and click **Save**."
    )

    cfg = load_active_config()

    col_m, col_k = st.columns(2)
    with col_m:
        model_type = st.selectbox(
            "Model type", ["svm", "rf"],
            index=["svm", "rf"].index(cfg.get("model_type", "svm")),
        )
    with col_k:
        kernel = st.selectbox(
            "SVM kernel", ["rbf", "linear", "poly"],
            index=["rbf", "linear", "poly"].index(cfg.get("kernel", "rbf")),
            disabled=(model_type != "svm"),
        )

    col_c, col_g = st.columns(2)
    with col_c:
        C_val = st.number_input(
            "SVM C", min_value=0.01, max_value=1000.0,
            value=float(cfg.get("C", 10.0)), step=1.0,
            disabled=(model_type != "svm"),
        )
    with col_g:
        gamma = st.selectbox(
            "SVM gamma", ["scale", "auto"],
            index=["scale", "auto"].index(cfg.get("gamma", "scale")),
            disabled=(model_type != "svm"),
        )

    col_np, col_ch = st.columns(2)
    with col_np:
        n_points = st.slider(
            "n_points (resampling)", min_value=50, max_value=200,
            value=int(cfg.get("n_points", 100)), step=10,
        )
    with col_ch:
        channels_opts = ["accel", "accel+gyro", "accel+gravity", "accel+gyro+grav", "gyro", "gravity"]
        ch_val = cfg.get("channels", "accel")
        channels = st.selectbox(
            "Sensor channels",
            channels_opts,
            index=channels_opts.index(ch_val) if ch_val in channels_opts else 0,
        )

    col_ne, col_md = st.columns(2)
    with col_ne:
        n_estimators = st.number_input(
            "RF n_estimators", min_value=10, max_value=1000,
            value=int(cfg.get("n_estimators", 100)), step=10,
            disabled=(model_type != "rf"),
        )
    with col_md:
        max_depth = st.number_input(
            "RF max_depth", min_value=1, max_value=50,
            value=int(cfg.get("max_depth", 3)), step=1,
            disabled=(model_type != "rf"),
        )

    if st.button("Save model config", type="primary"):
        new_cfg = {
            **cfg,  # preserve any experiment-only keys (channels, feature_set, etc.)
            "model_type": model_type,
            "kernel": kernel,
            "C": C_val,
            "gamma": gamma,
            "n_points": n_points,
            "channels": channels,
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
        }
        save_active_config(new_cfg)
        st.session_state.pop("eval_results", None)
        st.success(f"Saved to `{BEST_CFG_PATH}`.")

    st.divider()
    st.subheader("Current best_config.json")
    if BEST_CFG_PATH.exists():
        st.json(load_active_config())
    else:
        st.info("No `best_config.json` yet. Run Experiments or save a config above.")
