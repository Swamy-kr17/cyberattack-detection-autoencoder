"""Reusable inference pipeline for anomaly scoring and cyberattack classification."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import MODEL_PATH, PREPROCESSOR_PATH, THRESHOLD_CONFIG_PATH
from src.model import compute_reconstruction_errors
from src.preprocessing import NetworkTrafficPreprocessor


@dataclass
class InferenceArtifacts:
    """Loaded model, fitted preprocessor, calibrated thresholds, and feature mapping."""

    model: tf.keras.Model
    preprocessor: NetworkTrafficPreprocessor
    threshold_config: dict[str, Any]
    feature_mapping: dict[str, list[int]]


def load_artifacts(
    model_path: Path = MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    threshold_config_path: Path = THRESHOLD_CONFIG_PATH,
) -> InferenceArtifacts:
    """Load saved autoencoder model, preprocessor, and calibrated threshold config."""
    m_path = Path(model_path)
    p_path = Path(preprocessor_path)
    t_path = Path(threshold_config_path)

    if not m_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {m_path}")
    if not t_path.is_file():
        raise FileNotFoundError(f"Threshold config not found: {t_path}")

    preprocessor = NetworkTrafficPreprocessor.load(p_path)
    model = tf.keras.models.load_model(m_path)
    threshold_config = json.loads(t_path.read_text(encoding="utf-8"))

    if "thresholds" not in threshold_config or not threshold_config["thresholds"]:
        raise ValueError(f"Invalid threshold config (missing 'thresholds'): {t_path}")

    expected_dim = len(preprocessor.processed_feature_names)
    if model.input_shape[-1] != expected_dim or model.output_shape[-1] != expected_dim:
        raise ValueError(
            f"Model dimensions ({model.input_shape[-1]} -> {model.output_shape[-1]}) "
            f"do not match preprocessor output dimension ({expected_dim})."
        )

    return InferenceArtifacts(
        model=model,
        preprocessor=preprocessor,
        threshold_config=threshold_config,
        feature_mapping=preprocessor.get_original_feature_mapping(),
    )


def resolve_threshold(
    threshold_config: dict[str, Any],
    threshold_name: str | None = None,
    custom_threshold: float | None = None,
) -> tuple[str, float]:
    """Resolve either a calibrated named threshold or a validated custom value."""
    if custom_threshold is not None:
        val = float(custom_threshold)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"custom_threshold must be finite and >= 0, got {val}")
        return "custom", val

    selected_name = threshold_name or threshold_config.get("recommended_threshold_name")
    if not selected_name:
        raise ValueError("No threshold_name specified and no recommended default found.")

    thresholds = threshold_config.get("thresholds", {})
    if selected_name not in thresholds:
        available = sorted(thresholds.keys())
        raise KeyError(
            f"Unknown threshold '{selected_name}'. Available calibrated thresholds: {available}"
        )

    return selected_name, float(thresholds[selected_name]["threshold"])


def compute_original_feature_errors(
    feature_sq_err: np.ndarray,
    feature_mapping: dict[str, list[int]],
) -> pd.DataFrame:
    """Aggregate per-encoded-dimension squared error back to original UNSW-NB15 features."""
    sq_err = np.asarray(feature_sq_err, dtype=np.float64)
    if sq_err.ndim != 2:
        raise ValueError(f"Expected 2D squared-error array, got shape {sq_err.shape}")

    aggregated: dict[str, np.ndarray] = {}
    for orig_feat, indices in feature_mapping.items():
        if not indices:
            raise ValueError(f"Feature '{orig_feat}' has empty column index mapping.")
        aggregated[orig_feat] = np.mean(sq_err[:, indices], axis=1)

    return pd.DataFrame(aggregated)


def predict_records(
    df: pd.DataFrame,
    artifacts: InferenceArtifacts,
    threshold_name: str | None = None,
    custom_threshold: float | None = None,
    batch_size: int = 1024,
    include_feature_errors: bool = False,
) -> dict[str, Any]:
    """Score network traffic records and classify normal vs cyberattack anomalies."""
    selected_name, threshold_value = resolve_threshold(
        artifacts.threshold_config,
        threshold_name=threshold_name,
        custom_threshold=custom_threshold,
    )

    X_proc = artifacts.preprocessor.transform(df)
    sample_mse, feature_sq_err = compute_reconstruction_errors(
        artifacts.model, X_proc, batch_size=batch_size
    )
    predictions = (sample_mse >= threshold_value).astype(np.int64)

    results_df = pd.DataFrame(
        {
            "anomaly_score": sample_mse,
            "predicted_label": predictions,
            "predicted_status": np.where(predictions == 1, "Attack", "Normal"),
            "threshold_name": selected_name,
            "threshold_value": threshold_value,
        },
        index=df.index,
    )

    output: dict[str, Any] = {
        "threshold_name": selected_name,
        "threshold_value": threshold_value,
        "reconstruction_errors": sample_mse,
        "predictions": predictions,
        "results_df": results_df,
    }

    if include_feature_errors:
        feat_err_df = compute_original_feature_errors(
            feature_sq_err, artifacts.feature_mapping
        )
        feat_err_df.index = df.index
        output["feature_errors_df"] = feat_err_df

    return output
