"""Unit tests for Deep Autoencoder construction, training, persistence, and threshold calibration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.model import build_autoencoder, compute_reconstruction_errors, set_global_seed
from src.train import calibrate_thresholds, save_training_loss_plot


class TestModelAndTraining(unittest.TestCase):
    """Tests for symmetric autoencoder construction, fitting, saving/loading, and calibration."""

    def test_build_autoencoder_symmetric_shapes_and_validation(self) -> None:
        set_global_seed(42)
        model = build_autoencoder(input_dim=64)
        self.assertEqual(model.input_shape, (None, 64))
        self.assertEqual(model.output_shape, (None, 64))

        dense_units = [
            layer.units
            for layer in model.layers
            if isinstance(layer, tf.keras.layers.Dense)
        ]
        self.assertEqual(dense_units, [48, 24, 12, 24, 48, 64])

        with self.assertRaises(ValueError):
            build_autoencoder(input_dim=0)
        with self.assertRaises(ValueError):
            build_autoencoder(input_dim=64, bottleneck_dim=0)
        with self.assertRaises(ValueError):
            build_autoencoder(input_dim=64, dropout_rate=1.0)

    def test_training_save_load_and_reconstruction_errors(self) -> None:
        set_global_seed(42)
        rng = np.random.default_rng(42)
        X_train = rng.uniform(0.0, 1.0, size=(128, 64)).astype(np.float32)
        X_val = rng.uniform(0.0, 1.0, size=(32, 64)).astype(np.float32)

        model = build_autoencoder(input_dim=64, dropout_rate=0.0)
        history = model.fit(
            X_train,
            X_train,
            validation_data=(X_val, X_val),
            epochs=3,
            batch_size=32,
            verbose=0,
        )
        self.assertEqual(len(history.history["loss"]), 3)
        self.assertIn("val_loss", history.history)

        err_before, feat_err_before = compute_reconstruction_errors(model, X_val)
        self.assertEqual(err_before.shape, (32,))
        self.assertEqual(feat_err_before.shape, (32, 64))
        self.assertTrue(np.isfinite(err_before).all())
        self.assertTrue(np.isfinite(feat_err_before).all())

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "autoencoder.keras"
            plot_file = Path(tmp_dir) / "loss.png"
            model.save(model_file)
            reloaded = tf.keras.models.load_model(model_file)
            err_after, _ = compute_reconstruction_errors(reloaded, X_val)
            np.testing.assert_allclose(err_before, err_after, rtol=1e-5, atol=1e-6)

            save_training_loss_plot(
                {
                    "loss": [float(v) for v in history.history["loss"]],
                    "val_loss": [float(v) for v in history.history["val_loss"]],
                },
                plot_file,
            )
            self.assertTrue(plot_file.is_file())
            self.assertGreater(plot_file.stat().st_size, 0)

    def test_compute_reconstruction_errors_rejects_invalid_input(self) -> None:
        model = build_autoencoder(input_dim=64)
        bad_dim = np.zeros((4, 32), dtype=np.float32)
        with self.assertRaises(ValueError):
            compute_reconstruction_errors(model, bad_dim)

        bad_nan = np.zeros((4, 64), dtype=np.float32)
        bad_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compute_reconstruction_errors(model, bad_nan)

    def test_calibrate_thresholds_separates_normal_and_anomalies(self) -> None:
        set_global_seed(42)
        rng = np.random.default_rng(7)
        X_train = rng.uniform(0.0, 0.2, size=(128, 64)).astype(np.float32)
        X_val_norm = rng.uniform(0.0, 0.2, size=(40, 64)).astype(np.float32)
        X_val_atk = rng.uniform(3.0, 5.0, size=(40, 64)).astype(np.float32)
        X_val_mixed = np.vstack([X_val_norm, X_val_atk])
        y_val_mixed = np.array([0] * 40 + [1] * 40, dtype=np.int64)

        model = build_autoencoder(input_dim=64)
        model.fit(X_train, X_train, epochs=3, batch_size=32, verbose=0)

        cal = calibrate_thresholds(model, X_val_norm, X_val_mixed, y_val_mixed)
        self.assertIn("percentile_95", cal["thresholds"])
        self.assertIn("percentile_99", cal["thresholds"])
        self.assertIn("f1_optimal", cal["thresholds"])

        p95 = cal["thresholds"]["percentile_95"]["threshold"]
        p99 = cal["thresholds"]["percentile_99"]["threshold"]
        self.assertGreaterEqual(p99, p95)
        self.assertGreater(cal["thresholds"]["f1_optimal"]["f1"], 0.90)
        self.assertGreater(cal["validation_ranking_metrics"]["roc_auc"], 0.95)


if __name__ == "__main__":
    unittest.main()
