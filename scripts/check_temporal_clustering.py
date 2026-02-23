"""Check if training data has temporal clustering."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from cheedeh_train.data import _require_train_dir


def parse_timestamp(filename):
    """Extract timestamp from filename like gesture_z_20260210_175716.json."""
    try:
        parts = filename.replace(".json", "").split("_")
        if len(parts) >= 3:
            date_part = parts[-2]  # e.g., 20260210
            time_part = parts[-1]  # e.g., 175716
            timestamp_str = f"{date_part}_{time_part}"
            return datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=None,
                        help="Path to training data directory (overrides CHEEDEH_DATA_DIR)")
    args = parser.parse_args()
    train_dir = args.train_dir or _require_train_dir()

    print("=" * 70)
    print("TEMPORAL CLUSTERING ANALYSIS")
    print("=" * 70 + "\n")

    files = sorted(train_dir.glob("gesture_*.json"))
    print(f"Found {len(files)} files\n")

    # Parse timestamps and labels
    samples = []
    for path in files:
        with open(path) as f:
            rec = json.load(f)
        label = rec.get("gesture_name")
        timestamp = parse_timestamp(path.name)
        samples.append({
            "file": path.name,
            "label": label,
            "timestamp": timestamp,
            "path": path
        })

    # Sort by timestamp
    samples = [s for s in samples if s["timestamp"] is not None]
    samples.sort(key=lambda x: x["timestamp"])

    print(f"Parsed timestamps for {len(samples)}/{len(files)} files\n")

    # Check for temporal clustering
    print("-" * 70)
    print("TEMPORAL CLUSTERING BY LABEL:")
    print("-" * 70)

    # Group by 10-minute windows
    window_minutes = 10
    windows = defaultdict(lambda: Counter())

    for sample in samples:
        ts = sample["timestamp"]
        label = sample["label"]
        # Round to nearest window
        window_key = ts.replace(second=0, microsecond=0)
        window_key = window_key.replace(minute=(window_key.minute // window_minutes) * window_minutes)
        windows[window_key][label] += 1

    # Show windows with significant clustering
    print(f"\nCollection sessions ({window_minutes}-minute windows):\n")
    for window_key in sorted(windows.keys()):
        counts = windows[window_key]
        total = sum(counts.values())
        if total > 5:  # Only show significant sessions
            print(f"{window_key.strftime('%Y-%m-%d %H:%M')}: {total:3d} samples")
            for label, count in sorted(counts.items()):
                bar = "█" * (count // 2)
                print(f"  {label:>6}: {count:3d} {bar}")
            print()

    # Check label runs (consecutive samples of same label)
    print("-" * 70)
    print("LABEL RUNS (consecutive same-label samples):")
    print("-" * 70)

    runs = []
    current_label = None
    run_start = 0

    for i, sample in enumerate(samples):
        if sample["label"] != current_label:
            if current_label is not None and i - run_start > 3:
                runs.append({
                    "label": current_label,
                    "length": i - run_start,
                    "start_idx": run_start,
                    "end_idx": i - 1
                })
            current_label = sample["label"]
            run_start = i

    # Last run
    if len(samples) - run_start > 3:
        runs.append({
            "label": current_label,
            "length": len(samples) - run_start,
            "start_idx": run_start,
            "end_idx": len(samples) - 1
        })

    print(f"\nFound {len(runs)} runs of 4+ consecutive same-label samples:\n")
    for run in runs[:10]:  # Show first 10
        print(f"  {run['label']:>6}: {run['length']:3d} consecutive samples "
              f"(indices {run['start_idx']}-{run['end_idx']})")

    if len(runs) > 10:
        print(f"  ... and {len(runs) - 10} more")

    print("\n" + "=" * 70)
    print("ANALYSIS:")
    print("=" * 70)

    if len(runs) > 20:
        print("❌ SEVERE CLUSTERING: Data collected in batches!")
        print("   Cross-validation will fail because folds are too different.")
        print("\n   SOLUTION: Add shuffle=True to cross-validation")
    elif len(runs) > 10:
        print("⚠️  MODERATE CLUSTERING: Some batch collection detected")
        print("\n   SOLUTION: Add shuffle=True to cross-validation")
    else:
        print("✓ LOW CLUSTERING: Data is well-mixed")

    print()
    return 0


if __name__ == "__main__":
    exit(main())
