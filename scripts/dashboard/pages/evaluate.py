"""Evaluate & Experiments page.

Tab 1 — Evaluate: run the active model config against the test set.
Tab 2 — Experiments: sweep hyperparameters/features/channels, apply best config.
"""

import json

import plotly.graph_objects as go
import streamlit as st

from dashboard.shared import (
    CLASSES, BEST_CFG_PATH, SCRIPTS_DIR,
    get_test_dir, require_train_dir, run_script,
    load_active_config,
    cached_load_resampled,
)


def page_evaluate():
    st.title("Evaluate & Experiments")

    train_dir = require_train_dir()
    if train_dir is None:
        return

    cfg = load_active_config()
    with st.expander("Active configuration (best_config.json)", expanded=False):
        if BEST_CFG_PATH.exists():
            st.caption(f"`{BEST_CFG_PATH}` — edit in **Settings** or auto-tune via **Experiments** tab")
        else:
            st.caption("No `best_config.json` yet — showing defaults. Run **Experiments** to create one.")
        st.json(cfg)

    tab_eval, tab_exp = st.tabs(["Evaluate", "Experiments"])

    with tab_eval:
        _tab_evaluate(train_dir, cfg)

    with tab_exp:
        _tab_experiments()


# ---------------------------------------------------------------------------
# Evaluate tab
# ---------------------------------------------------------------------------

def _tab_evaluate(train_dir, cfg):
    with st.expander("How to read these results", expanded=False):
        st.markdown(
            "Classifiers are trained on the **train** set and evaluated on the held-out **test** set.\n\n"
            "**Which metric to optimise?** Use **Macro F1** — it averages F1 across all classes equally, "
            "so a bad score on a small class counts just as much as a large one. "
            "Accuracy can look good even when the model ignores rare classes.\n\n"
            "**Confusion matrix** — rows = true labels, columns = predicted. "
            "Dark diagonal cells = good.\n\n"
            "The configured model (★, from Settings) is shown alongside DTW and NearestCentroid for comparison. "
            "Run **Experiments** and apply the best config to update the configured model."
        )

    test_dir = get_test_dir()
    if test_dir is None:
        st.warning("Test directory not configured. Set it on the **Settings** page.")
        return

    n_points = cfg.get("n_points", 100)

    if st.button("Run Evaluation", type="primary", key="btn_run_eval"):
        st.session_state.pop("eval_results", None)
        cached_load_resampled.clear()

    if "eval_results" not in st.session_state:
        with st.spinner("Training and evaluating classifiers..."):
            try:
                from sklearn.metrics import (
                    accuracy_score, f1_score, precision_score,
                    recall_score, confusion_matrix, classification_report,
                )
                from cheedeh_train.classify import DTWClassifier, MLClassifier, NearestCentroidClassifier

                y_train, X_train = cached_load_resampled(str(train_dir), n_points=n_points)
                y_test, X_test = cached_load_resampled(str(test_dir), n_points=n_points)

                model_type = cfg.get("model_type", "SVM").lower()
                if model_type == "svm":
                    configured_clf = lambda: MLClassifier(
                        "svm", kernel=cfg.get("kernel", "rbf"),
                        C=cfg.get("C", 10.0), gamma="scale",
                    )
                    configured_name = f"SVM {cfg.get('kernel','rbf')} C={cfg.get('C',10.0)}"
                else:
                    configured_clf = lambda: MLClassifier(
                        "rf", n_estimators=cfg.get("n_estimators", 100),
                        max_depth=cfg.get("max_depth", 3),
                    )
                    configured_name = f"RF n={cfg.get('n_estimators',100)} d={cfg.get('max_depth',3)}"

                classifiers = {
                    "DTW": DTWClassifier,
                    "NearestCentroid": NearestCentroidClassifier,
                    configured_name: configured_clf,
                }
                present_classes = sorted(
                    set(y_test) | set(y_train),
                    key=lambda c: CLASSES.index(c) if c in CLASSES else 99,
                )
                results = {}
                for name, factory in classifiers.items():
                    clf = factory()
                    clf.fit(X_train, y_train)
                    preds = clf.predict(X_test)
                    results[name] = {
                        "accuracy": accuracy_score(y_test, preds),
                        "macro_f1": f1_score(y_test, preds, average="macro", zero_division=0),
                        "macro_precision": precision_score(y_test, preds, average="macro", zero_division=0),
                        "macro_recall": recall_score(y_test, preds, average="macro", zero_division=0),
                        "confusion_matrix": confusion_matrix(y_test, preds, labels=present_classes),
                        "report": classification_report(y_test, preds, labels=present_classes,
                                                        output_dict=True, zero_division=0),
                        "classes": present_classes,
                        "is_configured": (name == configured_name),
                    }
                st.session_state["eval_results"] = results
                st.session_state["eval_configured_name"] = configured_name
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
                import traceback; st.code(traceback.format_exc())
                return

    results = st.session_state.get("eval_results")
    if not results:
        st.info("Click **Run Evaluation** to start.")
        return

    import pandas as pd
    configured_name = st.session_state.get("eval_configured_name", "")
    rows = []
    for name, r in results.items():
        row = {
            "Classifier": f"★ {name}" if r.get("is_configured") else name,
            "Accuracy": f"{r['accuracy']:.3f}",
            "Macro F1": f"{r['macro_f1']:.3f}",
            "Precision": f"{r['macro_precision']:.3f}",
            "Recall": f"{r['macro_recall']:.3f}",
        }
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Detailed results")
    selected_clf = st.selectbox("Select classifier", list(results.keys()),
                                index=list(results.keys()).index(configured_name)
                                if configured_name in results else 0)
    r = results[selected_clf]
    present_classes = r["classes"]

    col_cm, col_pc = st.columns(2)
    with col_cm:
        st.markdown("**Confusion matrix**")
        cm = r["confusion_matrix"].astype(float)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm / row_sums
        fig_cm = go.Figure(go.Heatmap(
            z=cm_norm, x=present_classes, y=present_classes,
            text=r["confusion_matrix"], texttemplate="%{text}",
            colorscale="Blues", showscale=True, zmin=0, zmax=1,
        ))
        fig_cm.update_layout(
            xaxis_title="Predicted", yaxis_title="True",
            height=350, margin=dict(l=0, r=0, t=10, b=0),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_pc:
        st.markdown("**Per-class metrics**")
        report = r["report"]
        metric_classes = [c for c in present_classes if c in report]
        fig_pc = go.Figure()
        for metric, color in [("precision", "#4C9BE8"), ("recall", "#F5A623"), ("f1-score", "#4CAF50")]:
            fig_pc.add_trace(go.Bar(
                name=metric.replace("-score", ""),
                x=metric_classes,
                y=[report[c][metric] for c in metric_classes],
                marker_color=color,
            ))
        fig_pc.update_layout(
            barmode="group", xaxis_title="Class", yaxis_title="Score",
            yaxis=dict(range=[0, 1.05]), height=350,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig_pc, use_container_width=True)


# ---------------------------------------------------------------------------
# Experiments tab
# ---------------------------------------------------------------------------

def _tab_experiments():
    with st.expander("What do these experiments do?", expanded=False):
        st.markdown(
            "Systematically finds the best model configuration for your data:\n\n"
            "- **A (hyperparams)** — sweeps SVM kernel/C/gamma and RF depth/n_estimators.\n"
            "- **B (features)** — tests feature subsets (drop temporal, keep segment-only, etc.).\n"
            "- **C (channels)** — compares 6 sensor combinations "
            "(accel only, accel+gyro, all 9 channels, …).\n"
            "- **D (threshold)** — compares training `none` as a class vs. confidence-threshold rejection.\n\n"
            "Results are written to `best_config.json`. "
            "All pages (Evaluate, Train & Export, Settings) read from that file automatically — "
            "no manual apply step needed."
        )

    col_sections, col_btn = st.columns([3, 1])
    with col_sections:
        sections = st.multiselect(
            "Sections to run",
            options=["A (hyperparams)", "B (features)", "C (channels)", "D (threshold)"],
            default=["A (hyperparams)", "B (features)", "C (channels)", "D (threshold)"],
        )
    with col_btn:
        st.write("")
        run_exp = st.button("Run Experiments", type="primary",
                            key="btn_run_exp", use_container_width=True)

    if run_exp:
        section_flags = [s[0] for s in sections]
        with st.spinner("Running experiments… (may take several minutes)"):
            res = run_script(
                SCRIPTS_DIR / "experiment_all.py",
                extra_args=(["--sections"] + section_flags) if section_flags else [],
            )
        st.session_state["_exp_result"] = res
        st.session_state.pop("eval_results", None)  # force re-eval with new config

    result = st.session_state.get("_exp_result")
    if result is not None:
        if result["returncode"] == 0:
            st.success("Experiments completed — `best_config.json` updated.")
        else:
            st.error(f"Failed (exit {result['returncode']})")
        with st.expander("Full output", expanded=(result["returncode"] != 0)):
            st.code(result["output"])

    if BEST_CFG_PATH.exists():
        st.divider()
        st.markdown(f"**`best_config.json`** — active across all pages:")
        st.json(load_active_config())
