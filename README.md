# cheedeh-train

Python ML pipeline for classifying phone gestures using IMU sensors (accelerometer, gyroscope, gravity). Trains and exports ONNX models for on-device inference in [cheedeh-collect](https://github.com/raven-wing/cheedeh-collect) (Android app).

## Gesture Classes

| Class | Gesture |
|-------|---------|
| `z`   | Draw a Z shape in the air |
| `m`   | Draw an M shape |
| `s`   | Draw an S shape |
| `o`   | Draw an O (circle) |
| `none` | Anything else (open-set rejection) |

## Data

Training data is available at: [ravenwing/cheedeh-IMU-data](https://huggingface.co/datasets/ravenwing/cheedeh-IMU-data)

The dataset contains JSON files with timestamped sensor readings:
- **Accelerometer** (`x`, `y`, `z`) — linear acceleration in m/s² (gravity removed via `TYPE_LINEAR_ACCELERATION`)
- **Gyroscope** (`gx`, `gy`, `gz`) — rotation rate in rad/s (optional)
- **Gravity** (`grx`, `gry`, `grz`) — gravity vector in m/s² (optional)

Each gesture is sampled at ~50 Hz and resampled to 100 fixed-length points for classification.

### Data Structure Terminology

Throughout the codebase, sensor data has shape `(n_samples, n_channels, n_points)`:

- **Samples** — Individual gesture recordings (e.g., one Z gesture, one M gesture)
- **Channels** — Sensor measurement streams / axes (e.g., `x`, `y`, `z`, `gx`, `gy`, `gz`)
  - 3 channels = accelerometer only (x, y, z)
  - 6 channels = accelerometer + gyroscope (x, y, z, gx, gy, gz)
  - 9 channels = all sensors (x, y, z, gx, gy, gz, grx, gry, grz)
- **Points** — Time steps in the resampled signal (fixed at 100 points per gesture)

Example: A dataset with 50 gestures using accel+gyro has shape `(50, 6, 100)`.

## Setup

Requires Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Configure data directory
cp .env.example .env
# Edit .env and set CHEEDEH_DATA_DIR to your data location
# Example: CHEEDEH_DATA_DIR=../data
```

**Note:** `CHEEDEH_DATA_DIR` must point to the directory containing your `training*/` and `test/` subdirectories. The Makefile automatically loads `.env` when running commands.

## Quick Start

The easiest way to work with this project is the **Streamlit dashboard**:

```bash
make dashboard
```

It provides a browser UI for browsing gesture samples, reviewing/relabeling suspicious data, evaluating classifiers, and exporting the ONNX model with a download button.

### All make targets

```bash
# Dashboard
make dashboard           # Streamlit UI (data review, evaluation, train & export)

# Data quality
make check-labels        # Find potentially mislabeled samples using cross-validation
make debug-cv            # Debug cross-validation accuracy issues
make check-clustering    # Check if data has temporal clustering

# Visualization
make view                # Interactive 3D gesture viewer (all samples)
make view-suspicious     # Interactive 3D viewer (only suspicious/mislabeled samples)

# Training pipeline
make explore             # Generate data visualization plots
make evaluate            # Evaluate all classifiers on train/test split
make experiment          # Sweep ~58 hyperparameter configurations
make experiment-combined # Test best config combinations
make experiment-channels # Compare sensor combinations (accel/gyro/gravity)
make experiment-threshold # Compare 5-class vs 4-class + confidence threshold for 'none'

# Export
make export              # Export final model to ONNX

# Convenience targets
make sweep               # Run all experiments in sequence
make pipeline            # Run explore -> evaluate -> sweep
make all                 # Full pipeline including export
```

## Workflow

The typical process from raw data to a deployed model:

### 1. Collect data

**Option A:** Download the pre-collected dataset from [HuggingFace](https://huggingface.co/datasets/ravenwing/cheedeh-IMU-data) and place JSON files into `../data/train/` (for training) and `../data/test/` (for evaluation).

**Option B:** Record your own gestures using [cheedeh-collect](https://github.com/raven-wing/cheedeh-collect) Android app.

Files are named `gesture_{label}_{timestamp}.json` and contain timestamped sensor readings.

### 2. Review data quality

```bash
make dashboard
```

Open the **Suspicious Samples** page and click *Run CV detection*. The dashboard uses 5-fold cross-validation to flag samples that the model consistently misclassifies. You can relabel or delete suspicious samples directly from the browser.

For command-line diagnostics:

```bash
make check-labels        # print flagged samples
make debug-cv            # compare train vs CV accuracy
make check-clustering    # detect temporal clustering in recordings
```

### 3. Evaluate classifiers

```bash
make evaluate
```

Trains all classifiers (DTW, Nearest Centroid, SVM, Random Forest) on the training set and reports accuracy, macro F1, and confusion matrices on the test set. The same evaluation is available interactively on the dashboard **Evaluate** page.

### 4. Tune hyperparameters

```bash
make experiment          # sweep ~58 SVM/RF configs, resolutions, feature ablation
make experiment-combined # test combinations of the best findings
make experiment-channels # compare accel-only vs accel+gyro vs accel+gyro+gravity
make experiment-threshold # compare trained 'none' class vs confidence threshold rejection
```

`experiment-threshold` is particularly useful if you want to explore replacing the trained `none` class with a confidence threshold: train only on z/m/s/o and reject predictions below a chosen probability threshold as "no gesture". It sweeps thresholds 0.0–0.9 and recommends an operating point.

### 5. Export the model

```bash
make export
```

Trains the best model (SVM rbf C=10) on all training data and exports `gesture_classifier.onnx` + `label_map.json`. Copy these to the Android app's assets. The **Train & Export** page in the dashboard does the same and provides direct download buttons.

## How It Works

Raw sensor data (variable-length, ~50 Hz) is resampled to 100 fixed-length points via linear interpolation. For each 3-axis sensor channel group, 52 features are extracted across 8 groups:
- Statistical (mean, std, min, max, range per axis)
- Energy (signal energy per axis)
- Energy ratios (normalized energy distribution)
- Temporal (zero crossings, peak counts, peak timing)
- Shape correlations (xy, xz, yz correlations)
- Reversals (direction change counts)
- Magnitude profile (magnitude statistics)
- Segment means (early/mid/late segment averages)

The features are scaled with `StandardScaler` and classified using SVM or Random Forest.

**Multi-sensor fusion:** When using multiple sensors (e.g., accel+gyro), features are extracted from each 3-axis group and concatenated (e.g., 3 axes → 52 features, 6 axes → 104 features, 9 axes → 156 features).

The current best **accel-only** model is **SVM rbf C=10** with all 52 features, achieving **0.793 macro F1** on the held-out test set.
