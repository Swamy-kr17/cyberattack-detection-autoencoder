"""Unit and integration tests for Phase 4 inference and hold-out evaluation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLS, TEST_CSV_PATH
from src.evaluate import (
    compute_classification_metrics,
    compute_per_attack_table,
    evaluate_subset,
    plot_confusion_matrices,
    plot_error_distribution,
    plot_pr_curves,
    plot_roc_curves,
)
from src.predict import load_artifacts, predict_records, resolve_threshold


class TestPredictAndEvaluate(unittest.TestCase):
    """Tests for artifact loading, inference scoring, metrics, and plot generation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.artifacts = load_artifacts()
        cls.sample_test_df = pd.read_csv(TEST_CSV_PATH, nrows=200)

    def test_load_artifacts_and_threshold_resolution(self) -> None:
        name, val = resolve_threshold(self.artifacts.threshold_config, "percentile_95")
        self.assertEqual(name, "percentile_95")
        self.assertGreater(val, 0.0)

        c_name, c_val = resolve_threshold(
            self.artifacts.threshold_config, custom_threshold=0.05
        )
        self.assertEqual(c_name, "custom")
        self.assertEqual(c_val, 0.05)

        with self.assertRaises(KeyError):
            resolve_threshold(self.artifacts.threshold_config, "nonexistent")
        with self.assertRaises(ValueError):
            resolve_threshold(self.artifacts.threshold_config, custom_threshold=-1.0)

    def test_predict_records_with_and_without_excluded_cols(self) -> None:
        res_full = predict_records(
            self.sample_test_df,
            self.artifacts,
            threshold_name="f1_optimal",
            include_feature_errors=True,
        )
        res_features_only = predict_records(
            self.sample_test_df[FEATURE_COLS],
            self.artifacts,
            threshold_name="f1_optimal",
            include_feature_errors=False,
        )

        np.testing.assert_allclose(
            res_full["reconstruction_errors"],
            res_features_only["reconstruction_errors"],
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_array_equal(
            res_full["predictions"], res_features_only["predictions"]
        )
        self.assertTrue(np.isfinite(res_full["reconstruction_errors"]).all())
        self.assertTrue(set(np.unique(res_full["predictions"]).tolist()).issubset({0, 1}))

        feat_df = res_full["feature_errors_df"]
        self.assertEqual(feat_df.shape, (len(self.sample_test_df), len(FEATURE_COLS)))
        self.assertTrue(np.isfinite(feat_df.to_numpy()).all())

    def test_classification_metrics_and_per_attack_table(self) -> None:
        y_true = np.array([0, 0, 1, 1, 1], dtype=np.int64)
        scores = np.array([0.01, 0.20, 0.05, 0.30, 0.40], dtype=np.float64)
        m = compute_classification_metrics(y_true, scores, threshold=0.10)
        # TN=1 (0.01), FP=1 (0.20), FN=1 (0.05), TP=2 (0.30, 0.40)
        self.assertEqual(m["confusion_matrix"], {"tn": 1, "fp": 1, "fn": 1, "tp": 2})
        self.assertAlmostEqual(m["false_positive_rate"], 0.5)
        self.assertAlmostEqual(m["false_negative_rate"], 1.0 / 3.0)
        self.assertAlmostEqual(m["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(m["recall"], 2.0 / 3.0)

        subset_res = evaluate_subset(
            y_true, scores, self.artifacts.threshold_config["thresholds"]
        )
        self.assertIn("roc_auc", subset_res)
        self.assertIn("pr_auc", subset_res)
        self.assertEqual(set(subset_res["thresholds"].keys()), {"percentile_95", "percentile_99", "f1_optimal"})

        attack_cats = pd.Series(["Normal", "Normal", "Exploits", "Generic", "Generic"])
        table = compute_per_attack_table(
            y_true,
            attack_cats,
            scores,
            self.artifacts.threshold_config["thresholds"],
            "unit_scope",
        )
        self.assertEqual(len(table), 9)  # 3 thresholds x 3 categories

    def test_plot_helpers_generate_files(self) -> None:
        y_full = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        scores_full = np.array([0.001, 0.002, 0.005, 0.010, 0.020, 0.030])
        thresholds = self.artifacts.threshold_config["thresholds"]

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            p1 = plot_roc_curves(y_full, scores_full, y_full, scores_full, thresholds, tmp / "roc.png")
            p2 = plot_pr_curves(y_full, scores_full, y_full, scores_full, thresholds, tmp / "pr.png")
            p3 = plot_confusion_matrices(y_full, scores_full, thresholds, tmp / "cm.png")
            p4 = plot_error_distribution(y_full, scores_full, thresholds, tmp / "err.png")
            for p in (p1, p2, p3, p4):
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
