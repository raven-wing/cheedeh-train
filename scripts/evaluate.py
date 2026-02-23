"""Train on training set, evaluate on held-out test set (multi-class)."""

from collections import Counter

import mlflow
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from cheedeh_train.classify import DTWClassifier, MLClassifier, NearestCentroidClassifier
from cheedeh_train.data import CLASSES, DATA_DIR, load_all_training, load_resampled

TEST_DIR = DATA_DIR / "test"


def train_and_test(classifier_factory, X_train, y_train, X_test):
    """Train on training set, predict on test set. Returns array of string predictions."""
    clf = classifier_factory()
    clf.fit(X_train, y_train)
    return clf.predict(X_test)


def print_metrics(name, labels, preds):
    """Print multi-class classification metrics."""
    acc = accuracy_score(labels, preds)
    present = sorted(set(labels) | set(preds), key=lambda c: CLASSES.index(c) if c in CLASSES else 99)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Accuracy: {acc:.3f}")
    print()
    print(classification_report(labels, preds, labels=present, zero_division=0))

    cm = confusion_matrix(labels, preds, labels=present)
    print("  Confusion Matrix:")
    print(f"  {'':>8}" + "".join(f"{c:>8}" for c in present))
    for i, cls in enumerate(present):
        print(f"  {cls:>8}" + "".join(f"{cm[i, j]:>8}" for j in range(len(present))))

    return acc


def print_class_counts(label, labels):
    """Print per-class sample counts."""
    counts = Counter(labels)
    print(f"{label}: {len(labels)} samples")
    for cls in CLASSES:
        if cls in counts:
            print(f"  {cls:>4}: {counts[cls]}")


def _log_classifier_run(run_name, classifier_type, y_test, preds):
    """Log a single classifier's evaluation metrics to MLflow."""
    present = sorted(set(y_test) | set(preds),
                     key=lambda c: CLASSES.index(c) if c in CLASSES else 99)
    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    report = classification_report(y_test, preds, labels=present,
                                   output_dict=True, zero_division=0)
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("classifier", classifier_type)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("macro_f1", macro_f1)
        for cls in present:
            mlflow.log_metric(f"f1_{cls}", report[cls]["f1-score"])


def main():
    mlflow.set_experiment("gesture-evaluate")
    print("Loading training data...")
    y_train, X_train = load_all_training()
    print_class_counts("Training set", y_train)

    print(f"\nLoading test data from {TEST_DIR}...")
    y_test, X_test = load_resampled(data_dir=TEST_DIR)
    print_class_counts("Test set", y_test)
    print()

    results = {}

    # --- Approach A: DTW ---
    print("Running DTW Nearest Template...")
    preds_dtw = train_and_test(DTWClassifier, X_train, y_train, X_test)
    results["DTW"] = print_metrics("Approach A: DTW Nearest Template", y_test, preds_dtw)
    _log_classifier_run("DTW", "DTW", y_test, preds_dtw)

    # --- Approach B: Nearest Centroid ---
    print("\nRunning Nearest Centroid...")
    preds_nc = train_and_test(NearestCentroidClassifier, X_train, y_train, X_test)
    results["Centroid"] = print_metrics("Approach B: Nearest Centroid", y_test, preds_nc)
    _log_classifier_run("Centroid", "NearestCentroid", y_test, preds_nc)

    # --- Approach C: SVM ---
    print("\nRunning SVM...")
    preds_svm = train_and_test(lambda: MLClassifier("svm"), X_train, y_train, X_test)
    results["SVM"] = print_metrics("Approach C1: SVM", y_test, preds_svm)
    _log_classifier_run("SVM", "SVM", y_test, preds_svm)

    # --- Approach C: Random Forest ---
    print("\nRunning Random Forest...")
    preds_rf = train_and_test(lambda: MLClassifier("rf"), X_train, y_train, X_test)
    results["RF"] = print_metrics("Approach C2: Random Forest", y_test, preds_rf)
    _log_classifier_run("RF", "RandomForest", y_test, preds_rf)

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  SUMMARY (Test Accuracy)")
    print(f"{'='*60}")
    for name, acc in results.items():
        bar = "#" * int(acc * 40)
        print(f"  {name:<12} {acc:.3f}  {bar}")

    best_name = max(results, key=results.get)
    print(f"\n  Best: {best_name} ({results[best_name]:.3f})")


if __name__ == "__main__":
    main()
