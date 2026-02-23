"""Shared utilities for experiment scripts."""

import mlflow
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(y_true, y_pred):
    """Compute accuracy and macro F1 score.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        tuple: (accuracy, macro_f1)
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, f1


def log_mlflow_run(run_name, params_dict, accuracy, macro_f1):
    """Log experiment run to MLflow with parameters and metrics.

    Args:
        run_name: Name for the MLflow run.
        params_dict: Dictionary of parameters to log.
        accuracy: Accuracy metric value.
        macro_f1: Macro F1 metric value.
    """
    with mlflow.start_run(run_name=run_name):
        for k, v in params_dict.items():
            mlflow.log_param(k, v)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("macro_f1", macro_f1)


def train_and_evaluate(model, X_train, y_train, X_test, y_test, run_name=None, params=None):
    """Train model, evaluate, and optionally log to MLflow.

    Args:
        model: Scikit-learn compatible model (must have fit/predict).
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        run_name: Optional MLflow run name.
        params: Optional dict of parameters to log to MLflow.

    Returns:
        tuple: (accuracy, macro_f1)
    """
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc, f1 = compute_metrics(y_test, preds)

    if run_name and params:
        log_mlflow_run(run_name, params, acc, f1)

    return acc, f1
