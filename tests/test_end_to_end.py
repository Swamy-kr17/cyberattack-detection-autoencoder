"""End-to-end integration tests for Phase 6 application verification."""

import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.streamlit_app import (
    get_cached_artifacts,
    load_saved_reports,
    validate_and_score_dataframe,
)
from src.config import (
    FEATURE_COLS,
    METRICS_DIR,
    MODEL_PATH,
    PLOTS_DIR,
    PREPROCESSOR_PATH,
    TEST_CSV_PATH,
    THRESHOLD_CONFIG_PATH,
)
from src.predict import predict_records


class TestEndToEndApplication(unittest.TestCase):
    """Verify all modules, saved artifacts, CSV upload/download, and dashboard controls."""

    def test_all_required_artifacts_exist_and_valid(self) -> None:
        required_files = [
            MODEL_PATH,
            PREPROCESSOR_PATH,
            THRESHOLD_CONFIG_PATH,
            METRICS_DIR / "training_history.json",
            METRICS_DIR / "test_metrics.json",
            METRICS_DIR / "per_attack_metrics.csv",
            PLOTS_DIR / "training_loss.png",
            PLOTS_DIR / "roc_curve.png",
            PLOTS_DIR / "precision_recall_curve.png",
            PLOTS_DIR / "confusion_matrix.png",
            PLOTS_DIR / "error_distribution.png",
        ]
        for path in required_files:
            self.assertTrue(Path(path).is_file(), f"Missing required artifact: {path}")
            self.assertGreater(Path(path).stat().st_size, 0, f"Empty artifact: {path}")

        test_metrics = json.loads((METRICS_DIR / "test_metrics.json").read_text(encoding="utf-8"))
        self.assertFalse(test_metrics["evaluation_policy"]["model_retrained"])
        self.assertFalse(test_metrics["evaluation_policy"]["thresholds_modified_on_test"])

    def test_csv_upload_prediction_and_download_roundtrip(self) -> None:
        artifacts = get_cached_artifacts()
        raw_df = pd.read_csv(TEST_CSV_PATH, nrows=30)

        # Simulate user uploading a CSV containing only the 42 model features (no id/label/attack_cat)
        csv_buffer = io.BytesIO(raw_df[FEATURE_COLS].to_csv(index=False).encode("utf-8"))
        uploaded_df = pd.read_csv(csv_buffer)

        for strategy in ("percentile_95", "percentile_99", "f1_optimal"):
            res = validate_and_score_dataframe(uploaded_df, artifacts, strategy)
            scored_df = res["scored_df"]
            self.assertEqual(len(scored_df), 30)
            self.assertIn("anomaly_score_mse", scored_df.columns)
            self.assertIn("prediction", scored_df.columns)
            self.assertTrue(
                set(scored_df["prediction"].unique()).issubset({"Normal", "Potential Anomaly"})
            )

            # Verify downloadable CSV round-trip
            download_bytes = scored_df.to_csv(index=False).encode("utf-8")
            reloaded_df = pd.read_csv(io.BytesIO(download_bytes))
            self.assertEqual(len(reloaded_df), 30)
            np.testing.assert_allclose(
                reloaded_df["anomaly_score_mse"].to_numpy(),
                scored_df["anomaly_score_mse"].to_numpy(),
                rtol=1e-6,
                atol=1e-7,
            )

        # Verify single-row CSV edge case
        single_res = predict_records(
            uploaded_df.iloc[[0]],
            artifacts,
            threshold_name="percentile_95",
            include_feature_errors=True,
        )
        self.assertEqual(len(single_res["results_df"]), 1)
        self.assertEqual(single_res["feature_errors_df"].shape, (1, len(FEATURE_COLS)))

    def test_dashboard_sidebar_controls_and_record_index_guard(self) -> None:
        at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        # Enable demo flows and select a higher row index
        at.checkbox(key="use_sample_flows").set_value(True).run()
        self.assertFalse(at.exception)
        at.selectbox(key="single_record_idx").set_value(15).run()
        self.assertFalse(at.exception)

        # Switch evaluation scope and threshold strategy via sidebar controls
        at.selectbox(key="eval_scope").set_value("dedup_non_overlapping_test").run()
        at.selectbox(key="threshold_strategy").set_value("percentile_99").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["latest_threshold_name"], "percentile_99")

        # Verify reports load cleanly
        _, test_metrics, per_attack = load_saved_reports()
        self.assertEqual(test_metrics["complete_official_test"]["total_records"], 82332)
        self.assertEqual(len(per_attack), 60)


if __name__ == "__main__":
    unittest.main()
