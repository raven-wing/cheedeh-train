"""Find potentially mislabeled training samples using cross-validation."""

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from cheedeh_train.classify import MLClassifier
from cheedeh_train.data import CLASSES, TRAIN_DIR, load_samples, load_all_training


def find_mislabeled_samples():
    """Use cross-validation to find potentially mislabeled training samples.

    Returns samples where the model consistently predicts a different label,
    which may indicate mislabeling.
    """
    print("Loading training data...")
    y_train, X_train = load_all_training()
    print(f"Loaded {len(y_train)} samples\n")

    # Build filename mapping the same way load_resampled() loads samples
    # Note: load_resampled() can skip samples missing required channels
    filenames = []
    files = sorted(TRAIN_DIR.glob("gesture_*.json"))

    for path in files:
        try:
            with open(path) as f:
                rec = json.load(f)
            label = rec.get("gesture_name")
            data = rec.get("data", [])

            # Check if sample would be loaded (same logic as load_resampled)
            if label in CLASSES and len(data) > 0:
                # Check if sample has required channels (x, y, z)
                if all(k in data[0] for k in ("x", "y", "z")):
                    filenames.append(path.name)
        except Exception:
            # Skip files that can't be loaded
            continue

    if len(filenames) != len(y_train):
        print(f"⚠️  Warning: filename count ({len(filenames)}) != sample count ({len(y_train)})")
        print(f"    Expected {len(y_train)} files but found {len(filenames)}")
        print("    File-to-sample mapping may be incorrect\n")

    # Train model and get cross-validated predictions
    print("Running 5-fold stratified cross-validation with shuffle...")
    clf = MLClassifier(model_type="svm", kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")

    # Use stratified k-fold with shuffle to handle temporal clustering
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Use cross_val_predict to get out-of-fold predictions for each sample
    y_pred = cross_val_predict(clf, X_train, y_train, cv=cv)

    # Calculate overall cross-validation accuracy
    from sklearn.metrics import accuracy_score
    cv_acc = accuracy_score(y_train, y_pred)
    print(f"Cross-validation accuracy: {cv_acc:.3f}")

    # Find misclassified samples
    misclassified_idx = np.where(y_pred != y_train)[0]

    print(f"Found {len(misclassified_idx)} misclassified samples ({len(misclassified_idx)/len(y_train)*100:.1f}%)\n")

    # Report suspicious files
    suspicious = []
    for idx in misclassified_idx:
        if idx < len(filenames):
            filename = filenames[idx]
            true_label = y_train[idx]
            pred_label = y_pred[idx]
            suspicious.append({
                "file": filename,
                "labeled_as": true_label,
                "predicted_as": pred_label,
                "index": idx
            })

    return suspicious


def main():
    print("=" * 70)
    print("FIND POTENTIALLY MISLABELED TRAINING SAMPLES")
    print("=" * 70 + "\n")

    suspicious = find_mislabeled_samples()

    if not suspicious:
        print("✅ All training samples are correctly classified!")
        print("   (No mislabeling detected)")
        return 0

    print("=" * 70)
    print("SUSPICIOUS FILES (potentially mislabeled):")
    print("=" * 70 + "\n")

    # Group by predicted label for easier review
    by_prediction = {}
    for item in suspicious:
        pred = item["predicted_as"]
        if pred not in by_prediction:
            by_prediction[pred] = []
        by_prediction[pred].append(item)

    for pred_label in sorted(by_prediction.keys()):
        items = by_prediction[pred_label]
        print(f"\nModel predicts these should be '{pred_label}':")
        print("-" * 70)
        for item in items:
            print(f"  📄 {item['file']}")
            print(f"     Currently labeled: {item['labeled_as']} → Model says: {item['predicted_as']}")

    print("\n" + "=" * 70)
    print(f"REVIEW NEEDED: {len(suspicious)} file(s)")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Check each file above in your data collection app")
    print("2. If mislabeled, relabel the gesture")
    print("3. Re-run training after fixing labels")

    return 1


if __name__ == "__main__":
    exit(main())
