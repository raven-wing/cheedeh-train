"""Debug cross-validation accuracy issue."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_predict, cross_val_score, StratifiedKFold

from cheedeh_train.classify import MLClassifier
from cheedeh_train.data import CLASSES, _require_train_dir, load_resampled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=None,
                        help="Path to training data directory (overrides CHEEDEH_DATA_DIR)")
    args = parser.parse_args()
    train_dir = args.train_dir or _require_train_dir()

    print("=" * 70)
    print("DEBUG: Cross-Validation vs Training Accuracy")
    print("=" * 70 + "\n")

    # Load data
    print("Loading training data...")
    y_train, X_train = load_resampled(data_dir=train_dir)
    print(f"Loaded {len(y_train)} samples")
    print(f"Shape: {X_train.shape}")
    print(f"Labels: {np.unique(y_train, return_counts=True)}\n")

    # Create classifier
    clf = MLClassifier(model_type="svm", kernel="rbf", C=10.0, gamma="scale", class_weight="balanced")

    # Test 1: Train on full training set, predict on same data
    print("-" * 70)
    print("TEST 1: Training set accuracy (overfitting check)")
    print("-" * 70)
    clf.fit(X_train, y_train)
    y_pred_train = clf.predict(X_train)
    train_acc = accuracy_score(y_train, y_pred_train)
    print(f"Training accuracy: {train_acc:.3f} ({train_acc*100:.1f}%)")
    if train_acc < 0.9:
        print("⚠️  Warning: Training accuracy should be high (>90%)")
        print("   Model may not be fitting correctly\n")
    else:
        print("✓ Training accuracy is high (model fits well)\n")

    # Test 2: Cross-validation scores (WITH SHUFFLE)
    print("-" * 70)
    print("TEST 2: Stratified CV with shuffle (fixes temporal clustering)")
    print("-" * 70)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_train, y_train, cv=cv)
    print(f"CV scores per fold: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.3f} ({cv_scores.mean()*100:.1f}%)")
    print(f"Std CV accuracy: {cv_scores.std():.3f}\n")

    # Test 3: Cross-validation predictions (WITH SHUFFLE)
    print("-" * 70)
    print("TEST 3: CV predictions with shuffle")
    print("-" * 70)
    y_pred_cv = cross_val_predict(clf, X_train, y_train, cv=cv)
    cv_acc = accuracy_score(y_train, y_pred_cv)
    print(f"CV prediction accuracy: {cv_acc:.3f} ({cv_acc*100:.1f}%)\n")

    # Confusion matrix
    print("-" * 70)
    print("Confusion Matrix (cross-validation):")
    print("-" * 70)
    cm = confusion_matrix(y_train, y_pred_cv, labels=CLASSES)
    print("\nTrue \\ Pred  ", end="")
    for cls in CLASSES:
        print(f"{cls:>8}", end="")
    print()
    print("-" * 70)
    for i, true_cls in enumerate(CLASSES):
        print(f"{true_cls:>12}  ", end="")
        for j in range(len(CLASSES)):
            print(f"{cm[i,j]:>8}", end="")
        print()
    print()

    # Analysis
    print("=" * 70)
    print("ANALYSIS:")
    print("=" * 70)

    if train_acc > 0.9 and cv_acc < 0.5:
        print("❌ PROBLEM: High training accuracy but low CV accuracy")
        print("   Likely causes:")
        print("   1. Many mislabeled samples in training data")
        print("   2. Overfitting to incorrect labels")
        print("   3. Data quality issues")
    elif train_acc < 0.9:
        print("❌ PROBLEM: Low training accuracy")
        print("   Likely causes:")
        print("   1. Model not fitting correctly")
        print("   2. Features not working well")
        print("   3. Data quality issues")
    elif cv_acc > 0.7:
        print("✓ GOOD: Cross-validation accuracy is reasonable")
    else:
        print("⚠️  WARNING: Moderate CV accuracy")
        print("   Some mislabeling or confusion between similar gestures")

    print()
    return 0


if __name__ == "__main__":
    exit(main())
