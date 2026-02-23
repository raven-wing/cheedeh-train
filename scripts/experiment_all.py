"""Unified experiment runner.

Sections:
  A — SVM / RF hyperparameter sweep
  B — Feature-selection combinations (using best hyperparams from A)
  C — Sensor channel comparison (accel / gyro / gravity combinations)
  D — Threshold-based 'none' rejection vs. trained 'none' class

Outputs a ranked table for each section and writes best_config.json
with the recommended model configuration for export.

Usage:
    uv run python scripts/experiment_all.py             # run all sections
    uv run python scripts/experiment_all.py --sections A C   # specific sections
    uv run python scripts/experiment_all.py --out my_config.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent.parent))

from cheedeh_train.classify import MLClassifier
from cheedeh_train.data import DATA_DIR, load_all_training, load_resampled
from cheedeh_train.features import ALL_FEATURE_INDICES, FEATURE_GROUPS, extract_all

TEST_DIR = DATA_DIR / "test"
N_POINTS = 100
GESTURE_CLASSES = ["z", "m", "s", "o"]
THRESHOLDS = [round(t, 1) for t in np.arange(0.0, 1.0, 0.1)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, f1


def _header(title):
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def _drop_groups(*names):
    removed = set()
    for n in names:
        removed.update(FEATURE_GROUPS[n])
    return [i for i in ALL_FEATURE_INDICES if i not in removed]


def _keep_groups(*names):
    kept = set()
    for n in names:
        kept.update(FEATURE_GROUPS[n])
    return sorted(kept)


# ---------------------------------------------------------------------------
# Section A: Hyperparameter sweep
# ---------------------------------------------------------------------------

def section_a(y_train, F_train, y_test, F_test):
    """Sweep SVM/RF hyperparameters. Returns best result dict."""
    _header("SECTION A  —  Hyperparameter Sweep")

    experiments = []

    # SVM: kernel / C / gamma
    for kernel in ["rbf", "linear"]:
        gammas = ["scale", "auto"] if kernel == "rbf" else ["scale"]
        for C in [0.1, 1, 10, 100]:
            for gamma in gammas:
                params = {"kernel": kernel, "C": C, "gamma": gamma, "class_weight": "balanced"}
                experiments.append({"name": f"SVM k={kernel} C={C} g={gamma}",
                                     "model": "svm", "params": params})

    # RF: n_estimators / max_depth
    for n_est in [50, 100, 200]:
        for max_depth in [3, 5, 10, None]:
            depth_str = str(max_depth) if max_depth is not None else "None"
            params = {"n_estimators": n_est, "max_depth": max_depth,
                      "random_state": 42, "class_weight": "balanced"}
            experiments.append({"name": f"RF n={n_est} d={depth_str}",
                                 "model": "rf", "params": params})

    scaler = StandardScaler().fit(F_train)
    F_tr = scaler.transform(F_train)
    F_te = scaler.transform(F_test)

    W = 38
    print(f"\n  {'Config':<{W}}  {'Acc':>7}  {'MacroF1':>8}")
    print(f"  {'-'*W}  {'-'*7}  {'-'*8}")

    results = []
    for cfg in experiments:
        if cfg["model"] == "svm":
            model = SVC(**cfg["params"])
        else:
            model = RandomForestClassifier(**cfg["params"])
        model.fit(F_tr, y_train)
        preds = model.predict(F_te)
        acc, f1 = _metrics(y_test, preds)
        results.append({"name": cfg["name"], "model": cfg["model"],
                        "params": cfg["params"], "acc": acc, "f1": f1})
        print(f"  {cfg['name']:<{W}}  {acc:>7.4f}  {f1:>8.4f}")

    results.sort(key=lambda r: (r["f1"], r["acc"]), reverse=True)
    print(f"\n  Top 5:")
    for i, r in enumerate(results[:5], 1):
        print(f"    {i}. {r['name']}  (acc={r['acc']:.4f}, F1={r['f1']:.4f})")

    best = results[0]
    print(f"\n  → Best: {best['name']}  F1={best['f1']:.4f}")
    return best


# ---------------------------------------------------------------------------
# Section B: Feature selection
# ---------------------------------------------------------------------------

def section_b(y_train, F_train, y_test, F_test):
    """Test feature subsets with SVM rbf C=10. Returns best result dict."""
    _header("SECTION B  —  Feature Selection")
    print("  (SVM rbf C=10, accel-only features)\n")

    def _svm():
        return SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")

    configs = [
        ("all features",                        ALL_FEATURE_INDICES),
        ("drop temporal",                       _drop_groups("temporal")),
        ("drop temporal + energy_ratio",         _drop_groups("temporal", "energy_ratio")),
        ("drop energy_ratio",                    _drop_groups("energy_ratio")),
        ("only segment+statistical+magnitude",   _keep_groups("segment", "statistical", "magnitude")),
        ("only segment+statistical",             _keep_groups("segment", "statistical")),
        ("only segment",                         _keep_groups("segment")),
    ]

    W = 46
    print(f"  {'Feature set':<{W}}  {'Feats':>5}  {'Acc':>7}  {'MacroF1':>8}")
    print(f"  {'-'*W}  {'-'*5}  {'-'*7}  {'-'*8}")

    results = []
    for name, cols in configs:
        scaler = StandardScaler()
        F_tr = scaler.fit_transform(F_train[:, cols])
        F_te = scaler.transform(F_test[:, cols])
        model = _svm()
        model.fit(F_tr, y_train)
        preds = model.predict(F_te)
        acc, f1 = _metrics(y_test, preds)
        results.append({"name": name, "cols": cols, "acc": acc, "f1": f1})
        print(f"  {name:<{W}}  {len(cols):>5}  {acc:>7.4f}  {f1:>8.4f}")

    results.sort(key=lambda r: (r["f1"], r["acc"]), reverse=True)
    best = results[0]
    print(f"\n  → Best: {best['name']}  ({len(best['cols'])} features, F1={best['f1']:.4f})")
    return best


# ---------------------------------------------------------------------------
# Section C: Sensor channel comparison
# ---------------------------------------------------------------------------

CHANNEL_CONFIGS = {
    "accel":            ("x",  "y",  "z"),
    "gyro":             ("gx", "gy", "gz"),
    "gravity":          ("grx", "gry", "grz"),
    "accel+gyro":       ("x",  "y",  "z",  "gx",  "gy",  "gz"),
    "accel+gravity":    ("x",  "y",  "z",  "grx", "gry", "grz"),
    "accel+gyro+grav":  ("x",  "y",  "z",  "gx",  "gy",  "gz",  "grx", "gry", "grz"),
}

SVM_PARAMS = {"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced"}
RF_PARAMS = {"n_estimators": 100, "max_depth": 3, "random_state": 42, "class_weight": "balanced"}


def section_c():
    """Compare sensor channel combinations. Returns best result dict."""
    _header("SECTION C  —  Sensor Channel Comparison")
    print()

    W = 22
    print(f"  {'Config':<{W}} {'#train':>7} {'#test':>6}  "
          f"{'SVM acc':>8} {'SVM F1':>7}  {'RF acc':>7} {'RF F1':>6}")
    print(f"  {'-'*70}")

    results = []
    for cfg_name, channels in CHANNEL_CONFIGS.items():
        y_train, X_train = load_all_training(channels=channels)
        y_test, X_test = load_resampled(data_dir=TEST_DIR, channels=channels)

        n_train, n_test = len(y_train), len(y_test)
        if n_train == 0 or n_test == 0:
            print(f"  {cfg_name:<{W}}  SKIPPED (no samples with all channels present)")
            continue

        svm = MLClassifier(model_type="svm", **SVM_PARAMS)
        svm.fit(X_train, y_train)
        svm_acc, svm_f1 = _metrics(y_test, svm.predict(X_test))

        rf = MLClassifier(model_type="rf", **RF_PARAMS)
        rf.fit(X_train, y_train)
        rf_acc, rf_f1 = _metrics(y_test, rf.predict(X_test))

        print(f"  {cfg_name:<{W}} {n_train:>7} {n_test:>6}  "
              f"{svm_acc:>8.3f} {svm_f1:>7.3f}  {rf_acc:>7.3f} {rf_f1:>6.3f}")

        results.append({"channels": cfg_name, "model": "svm", "acc": svm_acc, "f1": svm_f1})
        results.append({"channels": cfg_name, "model": "rf",  "acc": rf_acc,  "f1": rf_f1})

    results.sort(key=lambda r: (r["f1"], r["acc"]), reverse=True)
    print(f"\n  Top 3:")
    for i, r in enumerate(results[:3], 1):
        print(f"    {i}. {r['model'].upper()} channels={r['channels']:<20}  "
              f"acc={r['acc']:.3f}  F1={r['f1']:.3f}")

    best = results[0]
    print(f"\n  → Best: {best['model'].upper()} channels={best['channels']}  F1={best['f1']:.4f}")
    return best


# ---------------------------------------------------------------------------
# Section D: Threshold-based 'none' rejection
# ---------------------------------------------------------------------------

def _predict_with_threshold(model, scaler, F_test, threshold):
    F_scaled = scaler.transform(F_test)
    probas = model.predict_proba(F_scaled)
    preds = np.array(model.predict(F_scaled), dtype=object)
    preds[probas.max(axis=1) < threshold] = "none"
    return preds


def _gesture_f1(y_true, y_pred):
    mask = np.isin(y_true, GESTURE_CLASSES)
    if mask.sum() == 0:
        return float("nan")
    return f1_score(y_true[mask], y_pred[mask], labels=GESTURE_CLASSES,
                    average="macro", zero_division=0)


def _none_correct_rate(y_true, y_pred):
    mask = y_true == "none"
    if mask.sum() == 0:
        return float("nan")
    return (y_pred[mask] == "none").mean()


def _false_rejection_rate(y_true, y_pred):
    mask = np.isin(y_true, GESTURE_CLASSES)
    if mask.sum() == 0:
        return float("nan")
    return (y_pred[mask] == "none").mean()


def section_d(y_train, F_train, y_test, F_test):
    """Compare 5-class vs 4-class + threshold rejection. Returns recommendation dict."""
    _header("SECTION D  —  Threshold-based 'none' Rejection")
    print()

    y_train = np.array(y_train, dtype=object)
    y_test = np.array(y_test, dtype=object)

    # 5-class baseline
    scaler_5 = StandardScaler()
    F_tr5 = scaler_5.fit_transform(F_train)
    model_5 = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")
    model_5.fit(F_tr5, y_train)
    preds_5 = np.array(model_5.predict(scaler_5.transform(F_test)), dtype=object)
    acc_5 = accuracy_score(y_test, preds_5)
    f1_5  = f1_score(y_test, preds_5, average="macro", zero_division=0)
    gf1_5 = _gesture_f1(y_test, preds_5)
    ncr_5 = _none_correct_rate(y_test, preds_5)
    frr_5 = _false_rejection_rate(y_test, preds_5)
    print(f"  Baseline (5-class SVM):  acc={acc_5:.4f}  macroF1={f1_5:.4f}  "
          f"gestF1={gf1_5:.4f}  noneCorr={ncr_5:.4f}  falseRej={frr_5:.4f}")
    print()

    # 4-class + threshold sweep
    gesture_mask = np.isin(y_train, GESTURE_CLASSES)
    scaler_4 = StandardScaler()
    F_tr4 = scaler_4.fit_transform(F_train[gesture_mask])
    model_4 = SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", probability=True)
    model_4.fit(F_tr4, y_train[gesture_mask])

    W = 10
    print(f"  4-class + threshold sweep:")
    print(f"  {'Thresh':>7}  {'Acc':>{W}}  {'MacroF1':>{W}}  "
          f"{'GestF1':>{W}}  {'NoneCorr':>{W}}  {'FalseRej':>{W}}")
    print(f"  {'-'*64}")

    sweep = []
    for thr in THRESHOLDS:
        preds = _predict_with_threshold(model_4, scaler_4, F_test, thr)
        acc  = accuracy_score(y_test, preds)
        f1   = f1_score(y_test, preds, average="macro", zero_division=0)
        gf1  = _gesture_f1(y_test, preds)
        ncr  = _none_correct_rate(y_test, preds)
        frr  = _false_rejection_rate(y_test, preds)
        sweep.append(dict(threshold=thr, acc=acc, f1=f1, gf1=gf1, ncr=ncr, frr=frr))
        print(f"  {thr:>7.1f}  {acc:>{W}.4f}  {f1:>{W}.4f}  "
              f"{gf1:>{W}.4f}  {ncr:>{W}.4f}  {frr:>{W}.4f}")

    FRR_MAX = 0.10
    eligible = [r for r in sweep if not np.isnan(r["frr"]) and r["frr"] <= FRR_MAX]
    if eligible:
        best_thr = max(eligible, key=lambda r: r["gf1"] * r["ncr"])
    else:
        best_thr = max(sweep, key=lambda r: r["gf1"] if not np.isnan(r["gf1"]) else -1)

    use_threshold = best_thr["gf1"] > gf1_5
    print(f"\n  Recommended threshold: {best_thr['threshold']:.1f}  "
          f"(gestF1={best_thr['gf1']:.4f}, noneCorr={best_thr['ncr']:.4f}, "
          f"falseRej={best_thr['frr']:.4f})")
    print(f"\n  → {'4-class + threshold' if use_threshold else '5-class baseline'} recommended "
          f"({'threshold gives better gesture F1' if use_threshold else '5-class model is better overall'})")

    return {
        "baseline_f1": f1_5,
        "best_threshold": best_thr["threshold"],
        "threshold_gesture_f1": best_thr["gf1"],
        "use_threshold": use_threshold,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run all gesture classification experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--sections", nargs="+", choices=["A", "B", "C", "D"],
        default=["A", "B", "C", "D"],
        help="Sections to run (default: A B C D)",
    )
    parser.add_argument(
        "--out", default=None,
        help="Path to write best_config.json (default: <repo_root>/best_config.json)",
    )
    args = parser.parse_args()

    t_total = time.time()

    print("Loading data (accel-only, n_points=100)...")
    y_train, X_train = load_all_training(n_points=N_POINTS)
    y_test,  X_test  = load_resampled(data_dir=TEST_DIR, n_points=N_POINTS)
    print(f"  train={len(y_train)}  test={len(y_test)}")

    print("Extracting features...")
    F_train = extract_all(X_train)
    F_test  = extract_all(X_test)
    print(f"  {F_train.shape[1]} features per sample")

    results = {}
    if "A" in args.sections:
        results["hyperparams"] = section_a(y_train, F_train, y_test, F_test)
    if "B" in args.sections:
        results["features"] = section_b(y_train, F_train, y_test, F_test)
    if "C" in args.sections:
        results["channels"] = section_c()
    if "D" in args.sections:
        results["threshold"] = section_d(y_train, F_train, y_test, F_test)

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    _header("SUMMARY  —  Best Config per Section")
    print()
    if "hyperparams" in results:
        h = results["hyperparams"]
        print(f"  A (hyperparams) : {h['name']}  F1={h['f1']:.4f}")
    if "features" in results:
        f = results["features"]
        print(f"  B (features)    : {f['name']}  ({len(f['cols'])} features, F1={f['f1']:.4f})")
    if "channels" in results:
        c = results["channels"]
        print(f"  C (channels)    : {c['model'].upper()} channels={c['channels']}  F1={c['f1']:.4f}")
    if "threshold" in results:
        d = results["threshold"]
        print(f"  D (threshold)   : threshold={d['best_threshold']:.1f}  "
              f"use_threshold={d['use_threshold']}")

    # Build recommended config (default: SVM rbf C=10, accel-only, all features)
    recommended = {
        "model_type": "svm",
        "kernel": "rbf",
        "C": 10.0,
        "gamma": "scale",
        "n_points": N_POINTS,
        "channels": "accel",
        "feature_set": "all",
        "none_rejection": "trained_class",
    }

    if "hyperparams" in results and results["hyperparams"]["model"] == "svm":
        for k, v in results["hyperparams"]["params"].items():
            if k in ("kernel", "C", "gamma"):
                recommended[k] = v

    if "channels" in results:
        recommended["channels"] = results["channels"]["channels"]

    if "threshold" in results and results["threshold"]["use_threshold"]:
        recommended["none_rejection"] = "threshold"
        recommended["threshold"] = results["threshold"]["best_threshold"]

    print(f"\n  Recommended config (for export):")
    print(json.dumps(recommended, indent=4))

    out_path = args.out or str(Path(__file__).parent.parent / "best_config.json")
    with open(out_path, "w") as fout:
        json.dump(recommended, fout, indent=2)
    print(f"\n  Config written to: {out_path}")

    elapsed = time.time() - t_total
    print(f"\n  Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
