"""Automated tests for Phase 5 Streamlit SOC dashboard."""

import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.components import build_metric_card_html
from app.streamlit_app import (
    get_cached_artifacts,
    load_saved_reports,
    load_sample_test_rows,
    validate_and_score_dataframe,
)
from src.config import TEST_CSV_PATH


class TestStreamlitDashboard(unittest.TestCase):
    """Verify dashboard startup, artifact loading, CSV scoring, and error handling."""

    def test_metric_card_html_has_no_commonmark_breaks(self) -> None:
        cases = [
            build_metric_card_html("Processed Input Dim", "64 features", "From 42 raw attributes", "indigo"),
            build_metric_card_html("Autoencoder Params", "9,820", "Best epoch 79 / 80", "info"),
            build_metric_card_html("Accuracy", "0.8181", tone="info"),
            build_metric_card_html("Hold-Out Test Set", "82,332", "52,829 unique", "info", badge="FROZEN"),
        ]
        for markup in cases:
            self.assertNotIn("\n", markup)
            self.assertEqual(markup.count("<div"), markup.count("</div>"))
            self.assertEqual(markup.count("<span"), markup.count("</span>"))

    def test_app_startup_and_sample_scoring_via_apptest(self) -> None:
        at = AppTest.from_file("app/streamlit_app.py", default_timeout=60)
        at.run()
        self.assertFalse(at.exception, msg=f"App startup raised: {at.exception}")
        self.assertEqual(len(at.error), 0)

        # Ensure no markdown block contains blank lines or leading indentation that triggers raw HTML text
        html_blocks = [m.value for m in at.markdown if "<div" in m.value]
        self.assertGreater(len(html_blocks), 0)
        for block in html_blocks:
            self.assertFalse(block.startswith(" "), msg=f"Leading space in HTML block: {block[:80]}")
            self.assertNotIn("\n\n", block, msg=f"Blank line in HTML block: {block[:80]}")
            self.assertEqual(block.count("<div"), block.count("</div>"))

        overview_grids = [b for b in html_blocks if "Processed Input Dim" in b and "Autoencoder Params" in b]
        self.assertEqual(len(overview_grids), 1)
        self.assertIn("Train / Val Normal", overview_grids[0])
        self.assertIn("Hold-Out Test Set", overview_grids[0])

        # Enable 25-row sample flows demo to exercise Sections 4 and 5 end-to-end
        at.checkbox(key="use_sample_flows").set_value(True).run()
        self.assertFalse(at.exception, msg=f"Sample scoring raised: {at.exception}")
        self.assertEqual(len(at.error), 0)
        self.assertIn("latest_scored_df", at.session_state)
        self.assertEqual(len(at.session_state["latest_scored_df"]), 25)
        self.assertIn("latest_feature_errors_df", at.session_state)

    def test_artifact_and_report_loading(self) -> None:
        artifacts = get_cached_artifacts()
        self.assertEqual(artifacts.model.input_shape, (None, 64))
        history, test_metrics, per_attack = load_saved_reports()
        self.assertEqual(history["input_dim"], 64)
        self.assertIn("complete_official_test", test_metrics)
        self.assertIn("dedup_non_overlapping_test", test_metrics)
        self.assertFalse(per_attack.empty)

    def test_csv_scoring_and_invalid_input_handling(self) -> None:
        artifacts = get_cached_artifacts()
        sample_df = load_sample_test_rows(12)
        res = validate_and_score_dataframe(sample_df, artifacts, "percentile_95")
        scored = res["scored_df"]
        self.assertEqual(len(scored), 12)
        self.assertTrue(
            set(scored["prediction"].unique()).issubset({"Normal", "Potential Anomaly"})
        )
        self.assertTrue(np.isfinite(scored["anomaly_score_mse"]).all())

        # Empty DataFrame
        with self.assertRaises(ValueError):
            validate_and_score_dataframe(pd.DataFrame(), artifacts, "percentile_95")

        # Missing required feature columns
        bad_cols = sample_df.drop(columns=["dur", "proto"])
        with self.assertRaises(ValueError):
            validate_and_score_dataframe(bad_cols, artifacts, "percentile_95")

        # Non-numeric value in numeric column
        bad_val = sample_df.copy()
        bad_val["sbytes"] = bad_val["sbytes"].astype(object)
        bad_val.loc[0, "sbytes"] = "not_a_number"
        with self.assertRaises(ValueError):
            validate_and_score_dataframe(bad_val, artifacts, "percentile_95")

        # Infinite value in numeric column
        bad_inf = pd.read_csv(TEST_CSV_PATH, nrows=5)
        bad_inf.loc[0, "dur"] = np.inf
        with self.assertRaises(ValueError):
            validate_and_score_dataframe(bad_inf, artifacts, "percentile_95")


if __name__ == "__main__":
    unittest.main()
