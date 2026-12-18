"""Train the Deep Autoencoder on normal traffic and calibrate validation thresholds."""

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    METRICS_DIR,
    MODEL_PATH,
    PLOTS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    THRESHOLD_CONFIG_PATH,
)
from src.data_loader import prepare_datasets
from src.model import build_autoencoder, compute_reconstruction_errors, set_global_seed
from src.preprocessing import NetworkTrafficPreprocessor

TRAINING_HISTORY_PATH: Path = METRICS_DIR / "training_history.json"
LOSS_PLOT_PATH: Path = PLOTS_DIR / "training_loss.png"


def _evaluate_binary_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics for a given anomaly score threshold."""
    y_pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "false_positive_rate": fpr,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _find_f1_optimal_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    """Select the exact threshold maximizing F1 on training-derived mixed validation."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        raise ValueError("Unable to compute precision-recall thresholds on validation data.")

    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.where(denom > 0.0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def _summarize_error_distribution(errors: np.ndarray) -> dict[str, float]:
    """Compute descriptive statistics for reconstruction MSE values."""
    return {
        "count": int(len(errors)),
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors)),
        "min": float(np.min(errors)),
        "p50": float(np.percentile(errors, 50)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
    }


def calibrate_thresholds(
    model: tf.keras.Model,
    X_val_normal_proc: np.ndarray,
    X_val_mixed_proc: np.ndarray,
    y_val_mixed: np.ndarray,
) -> dict[str, Any]:
    """Calibrate and compare percentile and F1-optimal thresholds on validation data."""
    y_val = np.asarray(y_val_mixed, dtype=np.int64)
    val_normal_errors, _ = compute_reconstruction_errors(model, X_val_normal_proc)
    val_mixed_errors, _ = compute_reconstruction_errors(model, X_val_mixed_proc)

    p95_threshold = float(np.percentile(val_normal_errors, 95))
    p99_threshold = float(np.percentile(val_normal_errors, 99))
    f1_opt_threshold = _find_f1_optimal_threshold(y_val, val_mixed_errors)

    thresholds_eval = {
        "percentile_95": _evaluate_binary_threshold(y_val, val_mixed_errors, p95_threshold),
        "percentile_99": _evaluate_binary_threshold(y_val, val_mixed_errors, p99_threshold),
        "f1_optimal": _evaluate_binary_threshold(y_val, val_mixed_errors, f1_opt_threshold),
    }

    best_strategy = max(
        thresholds_eval.keys(), key=lambda name: thresholds_eval[name]["f1"]
    )

    return {
        "methodology": {
            "calibration_source": "Training-derived validation splits only (X_val_normal and X_val_mixed); official testing set strictly excluded.",
            "error_metric": "Mean Squared Error (MSE) across all processed features.",
            "percentile_95_definition": "95th percentile of reconstruction MSE on X_val_normal (unsupervised, ~5% target normal FPR).",
            "percentile_99_definition": "99th percentile of reconstruction MSE on X_val_normal (unsupervised, ~1% target normal FPR).",
            "f1_optimal_definition": "Exact F1-maximizing threshold from precision_recall_curve on X_val_mixed (val_normal + stratified training attacks).",
        },
        "recommended_threshold_name": best_strategy,
        "recommended_threshold_value": thresholds_eval[best_strategy]["threshold"],
        "validation_ranking_metrics": {
            "roc_auc": float(roc_auc_score(y_val, val_mixed_errors)),
            "pr_auc": float(average_precision_score(y_val, val_mixed_errors)),
        },
        "val_normal_error_stats": _summarize_error_distribution(val_normal_errors),
        "val_mixed_normal_error_stats": _summarize_error_distribution(
            val_mixed_errors[y_val == 0]
        ),
        "val_mixed_attack_error_stats": _summarize_error_distribution(
            val_mixed_errors[y_val == 1]
        ),
        "thresholds": thresholds_eval,
    }


def save_training_loss_plot(history_dict: dict[str, list[float]], plot_path: Path) -> Path:
    """Render and save training vs validation MSE loss curve."""
    out_path = Path(plot_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(epochs, history_dict["loss"], label="Training Loss (Normal)", linewidth=2)
    ax.plot(
        epochs,
        history_dict["val_loss"],
        label="Validation Loss (Normal)",
        linewidth=2,
        linestyle="--",
    )
    ax.set_title("Deep Autoencoder Training & Validation Reconstruction Loss (MSE)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_training_pipeline(
    epochs: int = 80,
    batch_size: int = 256,
    hidden_dims: tuple[int, ...] = (48, 24),
    bottleneck_dim: int = 12,
    dropout_rate: float = 0.10,
    l2_reg: float = 1e-5,
    learning_rate: float = 1e-3,
    early_stopping_patience: int = 8,
    lr_patience: int = 4,
    seed: int = RANDOM_SEED,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    model_path: Path = MODEL_PATH,
    threshold_config_path: Path = THRESHOLD_CONFIG_PATH,
    history_path: Path = TRAINING_HISTORY_PATH,
    loss_plot_path: Path = LOSS_PLOT_PATH,
) -> dict[str, Any]:
    """Execute end-to-end Phase 3 training and validation threshold calibration."""
    set_global_seed(seed)

    # 1. Load training and validation splits (testing set is NOT used here)
    split = prepare_datasets(random_state=seed)
    preprocessor = NetworkTrafficPreprocessor()
    X_train_normal_proc = preprocessor.fit_transform(split.X_train_normal)
    X_val_normal_proc = preprocessor.transform(split.X_val_normal)
    X_val_mixed_proc = preprocessor.transform(split.X_val_mixed)

    input_dim = X_train_normal_proc.shape[1]
    model = build_autoencoder(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        bottleneck_dim=bottleneck_dim,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        learning_rate=learning_rate,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_stopping_patience,
            min_delta=1e-6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # 2. Train strictly on X_train_normal and validate on X_val_normal
    start_time = time.perf_counter()
    history = model.fit(
        X_train_normal_proc,
        X_train_normal_proc,
        validation_data=(X_val_normal_proc, X_val_normal_proc),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    duration_seconds = float(time.perf_counter() - start_time)

    # 3. Persist preprocessor, model, and training history/plot
    preprocessor.save(preprocessor_path)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    history_dict = {
        key: [float(v) for v in vals] for key, vals in history.history.items()
    }
    best_epoch = int(np.argmin(history_dict["val_loss"]) + 1)

    history_payload: dict[str, Any] = {
        "seed": int(seed),
        "input_dim": int(input_dim),
        "architecture": {
            "hidden_dims": list(hidden_dims),
            "bottleneck_dim": int(bottleneck_dim),
            "dropout_rate": float(dropout_rate),
            "l2_reg": float(l2_reg),
            "learning_rate": float(learning_rate),
            "total_params": int(model.count_params()),
        },
        "training_params": {
            "max_epochs": int(epochs),
            "batch_size": int(batch_size),
            "early_stopping_patience": int(early_stopping_patience),
            "lr_patience": int(lr_patience),
        },
        "epochs_completed": int(len(history_dict["loss"])),
        "best_epoch": best_epoch,
        "training_duration_seconds": duration_seconds,
        "final_train_loss": float(history_dict["loss"][-1]),
        "final_val_loss": float(history_dict["val_loss"][-1]),
        "best_train_loss": float(history_dict["loss"][best_epoch - 1]),
        "best_val_loss": float(history_dict["val_loss"][best_epoch - 1]),
        "history": history_dict,
    }

    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    save_training_loss_plot(history_dict, loss_plot_path)

    # 4. Calibrate and compare thresholds strictly on training-derived validation splits
    calibration = calibrate_thresholds(
        model=model,
        X_val_normal_proc=X_val_normal_proc,
        X_val_mixed_proc=X_val_mixed_proc,
        y_val_mixed=split.y_val_mixed.to_numpy(),
    )
    calibration["input_dim"] = int(input_dim)
    calibration["processed_feature_names"] = preprocessor.processed_feature_names

    Path(threshold_config_path).parent.mkdir(parents=True, exist_ok=True)
    Path(threshold_config_path).write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )

    return {
        "history": history_payload,
        "calibration": calibration,
        "artifacts": {
            "preprocessor": str(preprocessor_path),
            "model": str(model_path),
            "threshold_config": str(threshold_config_path),
            "training_history": str(history_path),
            "loss_plot": str(loss_plot_path),
        },
    }


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("=== PHASE 3 TRAINING SUMMARY ===")
    print(json.dumps(summary["history"], indent=2))
    print("=== THRESHOLD CALIBRATION SUMMARY ===")
    print(json.dumps(summary["calibration"]["thresholds"], indent=2))
    print("Recommended threshold:", summary["calibration"]["recommended_threshold_name"])
    print("Validation ROC-AUC / PR-AUC:", summary["calibration"]["validation_ranking_metrics"])
