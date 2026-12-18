"""Hold-out test evaluation, threshold comparison, per-attack and duplicate analysis."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import METRICS_DIR, PLOTS_DIR, TEST_CSV_PATH, TRAIN_CSV_PATH
from src.data_loader import (
    compute_dedup_non_overlap_mask,
    load_raw_dataset,
    split_features_and_targets,
)
from src.model import compute_reconstruction_errors
from src.predict import (
    InferenceArtifacts,
    compute_original_feature_errors,
    load_artifacts,
)

TEST_METRICS_PATH: Path = METRICS_DIR / "test_metrics.json"
PER_ATTACK_METRICS_PATH: Path = METRICS_DIR / "per_attack_metrics.csv"
ROC_PLOT_PATH: Path = PLOTS_DIR / "roc_curve.png"
PR_PLOT_PATH: Path = PLOTS_DIR / "precision_recall_curve.png"
CM_PLOT_PATH: Path = PLOTS_DIR / "confusion_matrix.png"
ERROR_DIST_PLOT_PATH: Path = PLOTS_DIR / "error_distribution.png"

THRESHOLD_ORDER: list[str] = ["percentile_95", "percentile_99", "f1_optimal"]


def compute_classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute binary classification metrics including FPR and FNR for a fixed threshold."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(scores, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def _error_summary(errors: np.ndarray) -> dict[str, float]:
    """Summarize continuous MSE score statistics."""
    return {
        "count": int(len(errors)),
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors)),
        "min": float(np.min(errors)),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
    }


def evaluate_subset(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds_dict: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate ranking metrics and all calibrated thresholds on a given test subset."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(scores, dtype=np.float64)

    threshold_results: dict[str, Any] = {}
    for name in THRESHOLD_ORDER:
        if name not in thresholds_dict:
            raise KeyError(f"Expected calibrated threshold '{name}' in threshold_config.")
        t_val = float(thresholds_dict[name]["threshold"])
        threshold_results[name] = compute_classification_metrics(y_arr, score_arr, t_val)

    return {
        "total_records": int(len(y_arr)),
        "normal_records": int((y_arr == 0).sum()),
        "attack_records": int((y_arr == 1).sum()),
        "roc_auc": float(roc_auc_score(y_arr, score_arr)),
        "pr_auc": float(average_precision_score(y_arr, score_arr)),
        "normal_error_stats": _error_summary(score_arr[y_arr == 0]),
        "attack_error_stats": _error_summary(score_arr[y_arr == 1]),
        "thresholds": threshold_results,
    }


def compute_per_attack_table(
    y_true: np.ndarray,
    attack_cats: pd.Series,
    scores: np.ndarray,
    thresholds_dict: dict[str, Any],
    dataset_scope: str,
) -> pd.DataFrame:
    """Compute detection rate, category accuracy, and MSE stats for each attack_cat."""
    rows: list[dict[str, Any]] = []
    df_tmp = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=np.int64),
            "attack_cat": attack_cats.to_numpy(),
            "score": np.asarray(scores, dtype=np.float64),
        }
    )

    categories = sorted(df_tmp["attack_cat"].unique().tolist())
    for t_name in THRESHOLD_ORDER:
        t_val = float(thresholds_dict[t_name]["threshold"])
        for cat in categories:
            sub = df_tmp[df_tmp["attack_cat"] == cat]
            n = int(len(sub))
            true_label = int(sub["y_true"].iloc[0])
            pred_attack = sub["score"].to_numpy() >= t_val
            detected_as_attack = int(pred_attack.sum())
            detection_rate = float(detected_as_attack / n) if n > 0 else 0.0
            correct = int((pred_attack.astype(np.int64) == true_label).sum())
            category_accuracy = float(correct / n) if n > 0 else 0.0

            rows.append(
                {
                    "dataset_scope": dataset_scope,
                    "threshold_name": t_name,
                    "threshold_value": t_val,
                    "attack_cat": cat,
                    "true_label": true_label,
                    "count": n,
                    "detected_as_attack": detected_as_attack,
                    "attack_flag_rate": detection_rate,
                    "category_accuracy": category_accuracy,
                    "mean_mse": float(sub["score"].mean()),
                    "median_mse": float(sub["score"].median()),
                    "p95_mse": float(np.percentile(sub["score"], 95)),
                }
            )

    return pd.DataFrame(rows)


def plot_roc_curves(
    y_full: np.ndarray,
    scores_full: np.ndarray,
    y_dedup: np.ndarray,
    scores_dedup: np.ndarray,
    thresholds_dict: dict[str, Any],
    out_path: Path = ROC_PLOT_PATH,
) -> Path:
    """Plot ROC curves for complete official test set and deduplicated subset."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fpr_full, tpr_full, _ = roc_curve(y_full, scores_full)
    auc_full = roc_auc_score(y_full, scores_full)

    fpr_dedup, tpr_dedup, _ = roc_curve(y_dedup, scores_dedup)
    auc_dedup = roc_auc_score(y_dedup, scores_dedup)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot(fpr_full, tpr_full, linewidth=2, label=f"Complete Test Set (AUC = {auc_full:.4f})")
    ax.plot(
        fpr_dedup,
        tpr_dedup,
        linewidth=2,
        linestyle="--",
        label=f"Dedup Non-Overlap Test (AUC = {auc_dedup:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.2, label="Random Baseline")

    markers = {"percentile_95": "o", "percentile_99": "s", "f1_optimal": "^"}
    for t_name in THRESHOLD_ORDER:
        t_val = float(thresholds_dict[t_name]["threshold"])
        m = compute_classification_metrics(y_full, scores_full, t_val)
        ax.scatter(
            m["false_positive_rate"],
            m["recall"],
            marker=markers[t_name],
            s=75,
            zorder=5,
            label=f"{t_name} (FPR={m['false_positive_rate']:.3f}, TPR={m['recall']:.3f})",
        )

    ax.set_title("ROC Curve — Deep Autoencoder Anomaly Detection (Hold-Out Test)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)


def plot_pr_curves(
    y_full: np.ndarray,
    scores_full: np.ndarray,
    y_dedup: np.ndarray,
    scores_dedup: np.ndarray,
    thresholds_dict: dict[str, Any],
    out_path: Path = PR_PLOT_PATH,
) -> Path:
    """Plot Precision-Recall curves for complete and deduplicated test sets."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    prec_full, rec_full, _ = precision_recall_curve(y_full, scores_full)
    ap_full = average_precision_score(y_full, scores_full)

    prec_dedup, rec_dedup, _ = precision_recall_curve(y_dedup, scores_dedup)
    ap_dedup = average_precision_score(y_dedup, scores_dedup)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    ax.plot(rec_full, prec_full, linewidth=2, label=f"Complete Test Set (PR-AUC = {ap_full:.4f})")
    ax.plot(
        rec_dedup,
        prec_dedup,
        linewidth=2,
        linestyle="--",
        label=f"Dedup Non-Overlap Test (PR-AUC = {ap_dedup:.4f})",
    )

    markers = {"percentile_95": "o", "percentile_99": "s", "f1_optimal": "^"}
    for t_name in THRESHOLD_ORDER:
        t_val = float(thresholds_dict[t_name]["threshold"])
        m = compute_classification_metrics(y_full, scores_full, t_val)
        ax.scatter(
            m["recall"],
            m["precision"],
            marker=markers[t_name],
            s=75,
            zorder=5,
            label=f"{t_name} (P={m['precision']:.3f}, R={m['recall']:.3f})",
        )

    ax.set_title("Precision-Recall Curve — Deep Autoencoder (Hold-Out Test)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)


def plot_confusion_matrices(
    y_full: np.ndarray,
    scores_full: np.ndarray,
    thresholds_dict: dict[str, Any],
    out_path: Path = CM_PLOT_PATH,
) -> Path:
    """Plot side-by-side confusion matrices for all three calibrated thresholds."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    for ax, t_name in zip(axes, THRESHOLD_ORDER):
        t_val = float(thresholds_dict[t_name]["threshold"])
        y_pred = (scores_full >= t_val).astype(np.int64)
        cm = confusion_matrix(y_full, y_pred, labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred Normal", "Pred Attack"],
            yticklabels=["True Normal", "True Attack"],
            ax=ax,
        )
        f1_val = f1_score(y_full, y_pred, zero_division=0)
        ax.set_title(f"{t_name}\n(thr={t_val:.6f}, F1={f1_val:.4f})")

    fig.suptitle("Hold-Out Test Confusion Matrices Across Calibrated Thresholds", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return Path(out_path)


def plot_error_distribution(
    y_full: np.ndarray,
    scores_full: np.ndarray,
    thresholds_dict: dict[str, Any],
    out_path: Path = ERROR_DIST_PLOT_PATH,
) -> Path:
    """Plot log10 reconstruction error distribution for normal vs attack test flows."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    eps = 1e-8
    log_norm = np.log10(np.maximum(scores_full[y_full == 0], eps))
    log_atk = np.log10(np.maximum(scores_full[y_full == 1], eps))

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.hist(log_norm, bins=80, density=True, alpha=0.55, label="Normal (label=0)")
    ax.hist(log_atk, bins=80, density=True, alpha=0.55, label="Attack (label=1)")

    colors = {"f1_optimal": "red", "percentile_95": "darkorange", "percentile_99": "purple"}
    for t_name in THRESHOLD_ORDER:
        t_val = float(thresholds_dict[t_name]["threshold"])
        ax.axvline(
            np.log10(max(t_val, eps)),
            color=colors[t_name],
            linestyle="--",
            linewidth=2,
            label=f"{t_name} ({t_val:.6f})",
        )

    ax.set_title("Test Reconstruction Error Distribution (log10 MSE)")
    ax.set_xlabel("log10(Reconstruction MSE)")
    ax.set_ylabel("Density")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return Path(out_path)


def run_evaluation_pipeline(
    artifacts: InferenceArtifacts | None = None,
    train_csv_path: Path = TRAIN_CSV_PATH,
    test_csv_path: Path = TEST_CSV_PATH,
    metrics_out_path: Path = TEST_METRICS_PATH,
    per_attack_out_path: Path = PER_ATTACK_METRICS_PATH,
    roc_plot_path: Path = ROC_PLOT_PATH,
    pr_plot_path: Path = PR_PLOT_PATH,
    cm_plot_path: Path = CM_PLOT_PATH,
    error_plot_path: Path = ERROR_DIST_PLOT_PATH,
) -> dict[str, Any]:
    """Run full Phase 4 hold-out test evaluation without retraining or threshold tuning."""
    loaded = load_artifacts() if artifacts is None else artifacts
    thresholds_dict = loaded.threshold_config["thresholds"]

    # Load train CSV solely to compute exact non-overlapping mask on test CSV
    train_df = load_raw_dataset(train_csv_path, "UNSW-NB15 Training Set")
    test_df = load_raw_dataset(test_csv_path, "UNSW-NB15 Testing Set")

    dedup_mask = compute_dedup_non_overlap_mask(train_df, test_df)
    X_test, y_test_s, attack_cat_test = split_features_and_targets(test_df)
    y_test = y_test_s.to_numpy(dtype=np.int64)

    X_test_proc = loaded.preprocessor.transform(X_test)
    scores_full, feature_sq_err_full = compute_reconstruction_errors(
        loaded.model, X_test_proc
    )

    y_dedup = y_test[dedup_mask]
    scores_dedup = scores_full[dedup_mask]
    attack_cat_dedup = attack_cat_test.iloc[dedup_mask].reset_index(drop=True)

    full_metrics = evaluate_subset(y_test, scores_full, thresholds_dict)
    dedup_metrics = evaluate_subset(y_dedup, scores_dedup, thresholds_dict)

    # Feature-level mean MSE comparison on hold-out test set
    feat_err_df = compute_original_feature_errors(
        feature_sq_err_full, loaded.feature_mapping
    )
    normal_feat_mean = feat_err_df.iloc[y_test == 0].mean().to_dict()
    attack_feat_mean = feat_err_df.iloc[y_test == 1].mean().to_dict()
    feature_diff_rank = sorted(
        (
            {
                "feature": feat,
                "normal_mean_mse": float(normal_feat_mean[feat]),
                "attack_mean_mse": float(attack_feat_mean[feat]),
                "attack_minus_normal": float(attack_feat_mean[feat] - normal_feat_mean[feat]),
            }
            for feat in feat_err_df.columns
        ),
        key=lambda item: item["attack_minus_normal"],
        reverse=True,
    )

    per_attack_full = compute_per_attack_table(
        y_test, attack_cat_test, scores_full, thresholds_dict, "complete_official_test"
    )
    per_attack_dedup = compute_per_attack_table(
        y_dedup, attack_cat_dedup, scores_dedup, thresholds_dict, "dedup_non_overlapping_test"
    )
    per_attack_all = pd.concat([per_attack_full, per_attack_dedup], ignore_index=True)

    Path(per_attack_out_path).parent.mkdir(parents=True, exist_ok=True)
    per_attack_all.to_csv(per_attack_out_path, index=False)

    plot_roc_curves(
        y_test, scores_full, y_dedup, scores_dedup, thresholds_dict, roc_plot_path
    )
    plot_pr_curves(
        y_test, scores_full, y_dedup, scores_dedup, thresholds_dict, pr_plot_path
    )
    plot_confusion_matrices(y_test, scores_full, thresholds_dict, cm_plot_path)
    plot_error_distribution(y_test, scores_full, thresholds_dict, error_plot_path)

    within_test_duplicates = int(
        test_df.duplicated(subset=loaded.preprocessor.feature_cols + ["label"], keep="first").sum()
    )
    removed_rows = int(len(test_df) - dedup_mask.sum())

    report: dict[str, Any] = {
        "evaluation_policy": {
            "model_retrained": False,
            "thresholds_modified_on_test": False,
            "recommended_threshold_name": loaded.threshold_config.get(
                "recommended_threshold_name"
            ),
        },
        "duplicate_and_overlap_summary": {
            "complete_test_rows": int(len(test_df)),
            "within_test_duplicate_rows": within_test_duplicates,
            "dedup_non_overlap_test_rows": int(dedup_mask.sum()),
            "total_removed_duplicate_or_overlap_rows": removed_rows,
            "removed_normal_rows": int(((y_test == 0) & (~dedup_mask)).sum()),
            "removed_attack_rows": int(((y_test == 1) & (~dedup_mask)).sum()),
        },
        "complete_official_test": full_metrics,
        "dedup_non_overlapping_test": dedup_metrics,
        "top_discriminative_features": feature_diff_rank[:15],
        "artifacts": {
            "test_metrics_json": str(metrics_out_path),
            "per_attack_metrics_csv": str(per_attack_out_path),
            "roc_curve_png": str(roc_plot_path),
            "precision_recall_curve_png": str(pr_plot_path),
            "confusion_matrix_png": str(cm_plot_path),
            "error_distribution_png": str(error_plot_path),
        },
    }

    Path(metrics_out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    eval_report = run_evaluation_pipeline()
    print(json.dumps(eval_report, indent=2))
