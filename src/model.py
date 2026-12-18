"""Symmetric Deep Autoencoder definition and reconstruction-error utilities."""

import os
import random
from typing import Sequence

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers

from src.config import RANDOM_SEED


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_autoencoder(
    input_dim: int = 64,
    hidden_dims: Sequence[int] = (48, 24),
    bottleneck_dim: int = 12,
    dropout_rate: float = 0.10,
    l2_reg: float = 1e-5,
    learning_rate: float = 1e-3,
) -> Model:
    """Build and compile a symmetric Deep Autoencoder for tabular anomaly detection.

    Architecture:
        Input(input_dim)
        -> Encoder: [Dense(h, ReLU, L2) -> BatchNorm -> Dropout] for h in hidden_dims
        -> Bottleneck: Dense(bottleneck_dim, ReLU, L2)
        -> Decoder: [Dense(h, ReLU, L2) -> BatchNorm -> Dropout] for h in reversed(hidden_dims)
        -> Output: Dense(input_dim, linear)

    A linear output layer is used alongside MSE loss so normal features scaled to
    [0, 1] are reconstructed accurately while unclipped out-of-range attack spikes
    preserve large reconstruction errors.
    """
    if input_dim <= 0:
        raise ValueError(f"input_dim must be positive, got {input_dim}")
    if bottleneck_dim <= 0:
        raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
    if not hidden_dims or any(h <= 0 for h in hidden_dims):
        raise ValueError(f"hidden_dims must contain positive integers, got {hidden_dims}")
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    if l2_reg < 0.0:
        raise ValueError(f"l2_reg must be non-negative, got {l2_reg}")

    reg = regularizers.l2(l2_reg) if l2_reg > 0.0 else None

    inputs = layers.Input(shape=(input_dim,), name="flow_input")
    x = inputs

    # Symmetric encoder
    for idx, units in enumerate(hidden_dims, start=1):
        x = layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=reg,
            name=f"enc_dense_{idx}",
        )(x)
        x = layers.BatchNormalization(name=f"enc_bn_{idx}")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"enc_drop_{idx}")(x)

    # Latent bottleneck
    x = layers.Dense(
        bottleneck_dim,
        activation="relu",
        kernel_regularizer=reg,
        name="bottleneck",
    )(x)

    # Symmetric decoder
    for idx, units in enumerate(reversed(hidden_dims), start=1):
        x = layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=reg,
            name=f"dec_dense_{idx}",
        )(x)
        x = layers.BatchNormalization(name=f"dec_bn_{idx}")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dec_drop_{idx}")(x)

    outputs = layers.Dense(
        input_dim,
        activation="linear",
        name="reconstruction_output",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="unsw_nb15_deep_autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mse"],
    )

    if model.output_shape != (None, input_dim):
        raise RuntimeError(
            f"Autoencoder output shape {model.output_shape} != (None, {input_dim})"
        )
    return model


def compute_reconstruction_errors(
    model: Model,
    X: np.ndarray,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-sample MSE and per-feature squared reconstruction errors.

    Returns:
        sample_mse: 1D float64 array of shape (n_samples,).
        feature_sq_err: 2D float64 array of shape (n_samples, n_features).
    """
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {X_arr.shape}")
    if not np.isfinite(X_arr).all():
        raise ValueError("Input matrix contains NaN or infinite values.")

    expected_dim = model.input_shape[-1]
    if X_arr.shape[1] != expected_dim:
        raise ValueError(
            f"Feature dimension mismatch: expected {expected_dim}, got {X_arr.shape[1]}"
        )

    reconstructed = model.predict(X_arr, batch_size=batch_size, verbose=0)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)

    if reconstructed.shape != X_arr.shape:
        raise RuntimeError(
            f"Reconstructed shape {reconstructed.shape} != input shape {X_arr.shape}"
        )
    if not np.isfinite(reconstructed).all():
        raise RuntimeError("Model reconstruction output contains NaN or infinite values.")

    feature_sq_err = np.square(X_arr.astype(np.float64) - reconstructed)
    sample_mse = np.mean(feature_sq_err, axis=1)

    if not np.isfinite(sample_mse).all():
        raise RuntimeError("Computed reconstruction MSE contains NaN or infinite values.")

    return sample_mse, feature_sq_err
