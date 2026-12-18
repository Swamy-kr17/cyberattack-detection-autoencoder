"""Unit and integration tests for Phase 2 data loading and leakage-safe preprocessing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_EXPECTED_COLUMNS,
    CATEGORICAL_COLS,
    EXCLUDED_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
)
from src.data_loader import (
    compute_dedup_non_overlap_mask,
    prepare_datasets,
    validate_dataframe_schema,
)
from src.preprocessing import NetworkTrafficPreprocessor


def _make_synthetic_df(n_rows: int = 10, seed: int = 0) -> pd.DataFrame:
    """Build a valid synthetic UNSW-NB15-like DataFrame for fast unit tests."""
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"id": np.arange(1, n_rows + 1)}
    for col in NUMERIC_COLS:
        data[col] = rng.uniform(0.0, 100.0, size=n_rows)
    data["proto"] = ["tcp" if i % 2 == 0 else "udp" for i in range(n_rows)]
    data["service"] = ["http" if i % 2 == 0 else "-" for i in range(n_rows)]
    data["state"] = ["FIN" if i % 2 == 0 else "CON" for i in range(n_rows)]
    data["attack_cat"] = ["Normal" if i < n_rows // 2 else "Generic" for i in range(n_rows)]
    data["label"] = [0 if i < n_rows // 2 else 1 for i in range(n_rows)]
    return pd.DataFrame(data)[ALL_EXPECTED_COLUMNS]


class TestSchemaAndUnitPreprocessing(unittest.TestCase):
    """Fast unit tests for schema guards, unseen categories, and serialization."""

    def test_schema_validation_rejects_missing_column(self) -> None:
        df = _make_synthetic_df(6).drop(columns=["dur"])
        with self.assertRaises(ValueError):
            validate_dataframe_schema(df, "Synthetic")

    def test_schema_validation_rejects_infinite_values(self) -> None:
        df = _make_synthetic_df(6)
        df.loc[0, "sbytes"] = np.inf
        with self.assertRaises(ValueError):
            validate_dataframe_schema(df, "Synthetic")

    def test_schema_validation_rejects_invalid_label(self) -> None:
        df = _make_synthetic_df(6)
        df.loc[0, "label"] = 2
        with self.assertRaises(ValueError):
            validate_dataframe_schema(df, "Synthetic")

    def test_fit_rejects_excluded_columns(self) -> None:
        df = _make_synthetic_df(10)
        pre = NetworkTrafficPreprocessor()
        for col in EXCLUDED_COLS:
            with self.assertRaises(ValueError):
                pre.fit(df[FEATURE_COLS + [col]])

    def test_unseen_categories_and_unclipped_outliers(self) -> None:
        train_df = _make_synthetic_df(12, seed=1)
        train_normal = train_df[train_df["label"] == 0][FEATURE_COLS].copy()

        pre = NetworkTrafficPreprocessor()
        X_train_proc = pre.fit_transform(train_normal)
        self.assertEqual(X_train_proc.dtype, np.float32)
        self.assertTrue(np.isfinite(X_train_proc).all())
        self.assertGreaterEqual(float(X_train_proc.min()), 0.0)
        self.assertLessEqual(float(X_train_proc.max()), 1.0 + 1e-6)

        test_df = train_normal.iloc[:2].copy()
        test_df.loc[test_df.index[0], "state"] = "UNSEEN_STATE"
        test_df.loc[test_df.index[0], "proto"] = "UNSEEN_PROTO"
        test_df.loc[test_df.index[1], "sbytes"] = 1e9

        X_test_proc = pre.transform(test_df)
        self.assertEqual(X_test_proc.shape[1], X_train_proc.shape[1])
        self.assertTrue(np.isfinite(X_test_proc).all())

        # Unseen proto and state columns must yield zeros while seen service remains active
        mapping = pre.get_original_feature_mapping()
        unseen_indices = mapping["proto"] + mapping["state"]
        self.assertTrue(np.all(X_test_proc[0, unseen_indices] == 0.0))
        self.assertEqual(float(np.sum(X_test_proc[0, mapping["service"]])), 1.0)

        # Extreme sbytes spike must not be clipped to 1.0
        sbytes_idx = mapping["sbytes"][0]
        self.assertGreater(float(X_test_proc[1, sbytes_idx]), 1.0)

    def test_save_load_roundtrip_and_feature_mapping(self) -> None:
        train_normal = _make_synthetic_df(10, seed=2)[FEATURE_COLS]
        pre = NetworkTrafficPreprocessor()
        X_orig = pre.fit_transform(train_normal)

        mapping = pre.get_original_feature_mapping()
        covered = sorted(idx for indices in mapping.values() for idx in indices)
        self.assertEqual(covered, list(range(len(pre.processed_feature_names))))

        with tempfile.TemporaryDirectory() as tmp_dir:
            artifact = Path(tmp_dir) / "preprocessor.joblib"
            pre.save(artifact)
            loaded = NetworkTrafficPreprocessor.load(artifact)
            X_loaded = loaded.transform(train_normal)
            np.testing.assert_array_equal(X_orig, X_loaded)

    def test_dedup_non_overlap_mask(self) -> None:
        train_df = _make_synthetic_df(4, seed=3)
        test_df = pd.concat(
            [
                train_df.iloc[[0]],  # overlaps with train
                _make_synthetic_df(4, seed=99),
            ],
            ignore_index=True,
        )
        test_df = pd.concat([test_df, test_df.iloc[[1]]], ignore_index=True)  # duplicate
        test_df["id"] = np.arange(1, len(test_df) + 1)

        mask = compute_dedup_non_overlap_mask(train_df, test_df)
        self.assertFalse(bool(mask[0]))
        self.assertFalse(bool(mask[-1]))
        self.assertEqual(int(mask.sum()), 4)


class TestUNSWNB15Integration(unittest.TestCase):
    """Integration tests on the real UNSW-NB15 training and testing CSVs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.split = prepare_datasets()
        cls.pre = NetworkTrafficPreprocessor()
        cls.X_train_proc = cls.pre.fit_transform(cls.split.X_train_normal)
        cls.X_val_norm_proc = cls.pre.transform(cls.split.X_val_normal)
        cls.X_val_mixed_proc = cls.pre.transform(cls.split.X_val_mixed)
        cls.X_test_proc = cls.pre.transform(cls.split.X_test)

    def test_no_excluded_columns_in_features(self) -> None:
        for df in (
            self.split.X_train_normal,
            self.split.X_val_normal,
            self.split.X_val_mixed,
            self.split.X_test,
        ):
            self.assertEqual(list(df.columns), FEATURE_COLS)
            for col in EXCLUDED_COLS:
                self.assertNotIn(col, df.columns)

    def test_split_counts_and_shapes(self) -> None:
        meta = self.split.metadata
        self.assertEqual(meta["raw_train_rows"], 175341)
        self.assertEqual(meta["raw_train_normal_rows"], 56000)
        self.assertEqual(meta["raw_train_attack_rows"], 119341)
        self.assertEqual(meta["train_normal_rows"] + meta["val_normal_rows"], 56000)
        self.assertEqual(meta["raw_test_rows"], 82332)

        n_proc = self.X_train_proc.shape[1]
        self.assertEqual(self.X_val_norm_proc.shape[1], n_proc)
        self.assertEqual(self.X_val_mixed_proc.shape[1], n_proc)
        self.assertEqual(self.X_test_proc.shape[1], n_proc)

        dedup_count = int(self.split.dedup_non_overlap_mask.sum())
        self.assertGreater(dedup_count, 0)
        self.assertLess(dedup_count, meta["raw_test_rows"])

    def test_test_only_categories_not_in_fitted_encoder(self) -> None:
        ohe = self.pre.transformer.named_transformers_["cat"].named_steps["encoder"]
        state_idx = CATEGORICAL_COLS.index("state")
        learned_states = set(ohe.categories_[state_idx].tolist())
        self.assertNotIn("ACC", learned_states)
        self.assertNotIn("CLO", learned_states)

    def test_all_transformed_matrices_finite(self) -> None:
        for arr in (
            self.X_train_proc,
            self.X_val_norm_proc,
            self.X_val_mixed_proc,
            self.X_test_proc,
        ):
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())

        self.assertGreaterEqual(float(self.X_train_proc.min()), 0.0)
        self.assertLessEqual(float(self.X_train_proc.max()), 1.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
