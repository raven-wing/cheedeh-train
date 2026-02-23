"""Export trained classifier pipeline (scaler + SVM) to ONNX format for Android.

Usage:
    uv run python scripts/export_onnx.py                    # use defaults
    uv run python scripts/export_onnx.py --config best_config.json
    uv run python scripts/export_onnx.py --C 100 --kernel linear
"""

import argparse
import json
from pathlib import Path

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from cheedeh_train.classify import MLClassifier
from cheedeh_train.data import CLASSES, load_all_training
from cheedeh_train.features import extract_all, get_feature_names


def main():
    parser = argparse.ArgumentParser(
        description="Train and export gesture classifier to ONNX.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default=None,
                        help="Path to best_config.json from experiment_all.py")
    parser.add_argument("--model",   default="svm",   choices=["svm", "rf"])
    parser.add_argument("--kernel",  default="rbf",   choices=["rbf", "linear", "poly"])
    parser.add_argument("--C",       default=10.0,    type=float)
    parser.add_argument("--gamma",   default="scale")
    parser.add_argument("--n-estimators", default=100, type=int)
    parser.add_argument("--max-depth",    default=3,   type=int)
    parser.add_argument("--n-points",     default=100, type=int)
    parser.add_argument("--out-dir",  default=None,
                        help="Directory to write ONNX/label_map files (default: scripts/)")
    args = parser.parse_args()

    # Load config from JSON if provided (overrides individual args)
    cfg = {}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        print(f"Loaded config from {args.config}: {cfg}")

    model_type  = cfg.get("model_type", args.model)
    kernel      = cfg.get("kernel",     args.kernel)
    C           = cfg.get("C",          args.C)
    gamma       = cfg.get("gamma",      args.gamma)
    n_estimators = cfg.get("n_estimators", args.n_estimators)
    max_depth   = cfg.get("max_depth",  args.max_depth)
    n_points    = cfg.get("n_points",   args.n_points)

    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).parent

    print("Loading data...")
    labels, X = load_all_training(n_points=n_points)
    print(f"Dataset: {len(labels)} samples")

    # Encode string labels to integers for ONNX compatibility
    le = LabelEncoder()
    le.fit(CLASSES)  # fixed order
    y = le.transform(labels)

    # Train using MLClassifier with best hyperparameters
    print(f"Training model ({model_type})...")
    if model_type == "svm":
        clf = MLClassifier(
            model_type="svm",
            kernel=kernel,
            C=C,
            gamma=gamma,
            class_weight="balanced",
            probability=True,
        )
    else:
        clf = MLClassifier(
            model_type="rf",
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            class_weight="balanced",
        )
    clf.fit(X, labels)

    # Extract features for ONNX export (ONNX model takes features as input)
    F = extract_all(X)
    print(f"Features: {F.shape[1]} per sample")

    # Build sklearn pipeline from trained MLClassifier for ONNX export
    pipe = Pipeline([
        ("scaler", clf.scaler),
        ("clf", clf.model),
    ])

    # Train accuracy sanity check (not a test metric)
    train_acc = pipe.score(F, y)
    print(f"Train-set accuracy (not test): {train_acc:.3f}")

    # Convert to ONNX
    initial_type = [("features", FloatTensorType([None, F.shape[1]]))]
    onnx_model = convert_sklearn(pipe, initial_types=initial_type, target_opset=15)

    onnx_path = out_dir / "gesture_classifier.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"Saved {onnx_path}")

    # Save label mapping
    label_map_path = out_dir / "label_map.json"
    label_map = {int(i): str(cls) for i, cls in enumerate(le.classes_)}
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"Saved {label_map_path}: {label_map}")

    # Verify with ONNX Runtime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        input_name = sess.get_inputs()[0].name
        test_pred = sess.run(None, {input_name: F[:3].astype(np.float32)})
        predictions = test_pred[0]
        if isinstance(predictions[0], (int, np.integer)):
            pred_labels = [label_map[int(p)] for p in predictions]
        else:
            pred_labels = [str(p) for p in predictions]
        print(f"ONNX verification — first 3 predictions: {pred_labels} "
              f"(true: {list(labels[:3])})")
    except ImportError:
        print("Install onnxruntime to verify: pip install onnxruntime")

    # Print feature names for Kotlin implementation reference
    feature_names = get_feature_names()
    print(f"\nFeature extraction order ({len(feature_names)} features):")
    for i, name in enumerate(feature_names):
        print(f"  [{i:2d}] {name}")


if __name__ == "__main__":
    main()
