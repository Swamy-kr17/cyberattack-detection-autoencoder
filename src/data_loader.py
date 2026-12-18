"""Safe UNSW-NB15 dataset loading, schema validation, and leakage-free splitting."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_EXPECTED_COLUMNS,
    ATTACK_CAT_COL,
    CATEGORICAL_COLS,
    EXCLUDED_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    RANDOM_SEED,
    TARGET_COL,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VAL_ATTACK_RATIO,
    VAL_NORMAL_RATIO,
)


@dataclass
class DatasetSplit:
    """Container holding strictly separated training, validation, and testing splits."""

    X_train_normal: pd.DataFrame
    X_val_normal: pd.DataFrame
    X_val_mixed: pd.DataFrame
    y_val_mixed: pd.Series
    attack_cat_val_mixed: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    attack_cat_test: pd.Series
    dedup_non_overlap_mask: np.ndarray
    metadata: dict[str, Any]


def validate_dataframe_schema(df: pd.DataFrame, dataset_name: str) -> None:
    """Validate UNSW-NB15 columns, emptiness, binary labels, and numeric integrity."""
    if df.empty:
        raise ValueError(f"{dataset_name} is empty.")

    actual_cols = set(df.columns)
    expected_cols = set(ALL_EXPECTED_COLUMNS)
    missing_cols = sorted(expected_cols - actual_cols)
    extra_cols = sorted(actual_cols - expected_cols)
    if missing_cols or extra_cols:
        raise ValueError(
            f"{dataset_name} schema mismatch. Missing: {missing_cols}; Extra: {extra_cols}"
        )

    if df[TARGET_COL].isna().any():
        raise ValueError(f"{dataset_name} contains missing values in '{TARGET_COL}'.")

    unique_labels = set(df[TARGET_COL].unique().tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"{dataset_name} contains invalid '{TARGET_COL}' values: {sorted(unique_labels)}"
        )

    if df[ATTACK_CAT_COL].isna().any():
        raise ValueError(f"{dataset_name} contains missing values in '{ATTACK_CAT_COL}'.")

    for col in CATEGORICAL_COLS:
        if df[col].isna().any():
            raise ValueError(f"{dataset_name} contains missing values in '{col}'.")

    numeric_df = df[NUMERIC_COLS]
    if numeric_df.isna().any().any():
        bad_na = numeric_df.columns[numeric_df.isna().any()].tolist()
        raise ValueError(f"{dataset_name} contains NaN in numeric columns: {bad_na}")

    numeric_values = numeric_df.to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError(f"{dataset_name} contains infinite values in numeric columns.")


def load_raw_dataset(csv_path: Path, dataset_name: str) -> pd.DataFrame:
    """Load a raw UNSW-NB15 CSV file read-only and validate its schema."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"{dataset_name} file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip()
    df[ATTACK_CAT_COL] = df[ATTACK_CAT_COL].astype(str).str.strip()

    validate_dataframe_schema(df, dataset_name)
    return df


def split_features_and_targets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate model input features from excluded identifier and label columns."""
    features = df[FEATURE_COLS].copy()
    for col in EXCLUDED_COLS:
        if col in features.columns:
            raise RuntimeError(f"Excluded column '{col}' leaked into feature matrix.")

    labels = df[TARGET_COL].astype(np.int64).copy()
    attack_cats = df[ATTACK_CAT_COL].copy()
    return features, labels, attack_cats


def compute_dedup_non_overlap_mask(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Return boolean mask keeping unique test records that do not appear in train_df.

    Uniqueness and overlap are evaluated over all 42 input features plus `label`,
    ignoring `id` and `attack_cat`.
    """
    dedup_cols = FEATURE_COLS + [TARGET_COL]
    within_test_unique = ~test_df.duplicated(subset=dedup_cols, keep="first")

    train_index = pd.MultiIndex.from_frame(train_df[dedup_cols])
    test_index = pd.MultiIndex.from_frame(test_df[dedup_cols])
    not_in_train = ~test_index.isin(train_index)

    mask = (within_test_unique.to_numpy() & np.asarray(not_in_train, dtype=bool))
    return mask


def prepare_datasets(
    train_path: Path = TRAIN_CSV_PATH,
    test_path: Path = TEST_CSV_PATH,
    val_normal_ratio: float = VAL_NORMAL_RATIO,
    val_attack_ratio: float = VAL_ATTACK_RATIO,
    random_state: int = RANDOM_SEED,
) -> DatasetSplit:
    """Load UNSW-NB15 splits and build leakage-free train/val/test partitions.

    - Only normal records (`label == 0`) from the training CSV are used to build
      `X_train_normal` and `X_val_normal`.
    - `X_val_mixed` combines `X_val_normal` with a stratified validation sample of
      training attacks (`label == 1`) from the training CSV so threshold selection
      never touches the official testing CSV.
    - The official testing CSV (`X_test`) is preserved strictly for final evaluation,
      alongside `dedup_non_overlap_mask` for deduplicated, non-overlapping testing.
    """
    if not (0.0 < val_normal_ratio < 1.0):
        raise ValueError(f"val_normal_ratio must be in (0, 1), got {val_normal_ratio}")
    if not (0.0 < val_attack_ratio < 1.0):
        raise ValueError(f"val_attack_ratio must be in (0, 1), got {val_attack_ratio}")

    train_df = load_raw_dataset(train_path, "UNSW-NB15 Training Set")
    test_df = load_raw_dataset(test_path, "UNSW-NB15 Testing Set")

    train_normal_df = train_df[train_df[TARGET_COL] == 0].copy()
    train_attack_df = train_df[train_df[TARGET_COL] == 1].copy()

    normal_train_part, normal_val_part = train_test_split(
        train_normal_df,
        test_size=val_normal_ratio,
        random_state=random_state,
        shuffle=True,
    )

    _, attack_val_part = train_test_split(
        train_attack_df,
        test_size=val_attack_ratio,
        random_state=random_state,
        stratify=train_attack_df[ATTACK_CAT_COL],
        shuffle=True,
    )

    val_mixed_df = pd.concat([normal_val_part, attack_val_part], axis=0)
    val_mixed_df = val_mixed_df.sample(frac=1.0, random_state=random_state).reset_index(
        drop=True
    )

    X_train_normal, _, _ = split_features_and_targets(
        normal_train_part.reset_index(drop=True)
    )
    X_val_normal, _, _ = split_features_and_targets(
        normal_val_part.reset_index(drop=True)
    )
    X_val_mixed, y_val_mixed, attack_cat_val_mixed = split_features_and_targets(
        val_mixed_df
    )
    X_test, y_test, attack_cat_test = split_features_and_targets(
        test_df.reset_index(drop=True)
    )

    dedup_mask = compute_dedup_non_overlap_mask(train_df, test_df)

    metadata: dict[str, Any] = {
        "raw_train_rows": int(len(train_df)),
        "raw_train_normal_rows": int(len(train_normal_df)),
        "raw_train_attack_rows": int(len(train_attack_df)),
        "train_normal_rows": int(len(X_train_normal)),
        "val_normal_rows": int(len(X_val_normal)),
        "val_attack_rows": int(len(attack_val_part)),
        "val_mixed_rows": int(len(X_val_mixed)),
        "raw_test_rows": int(len(test_df)),
        "raw_test_normal_rows": int((y_test == 0).sum()),
        "raw_test_attack_rows": int((y_test == 1).sum()),
        "dedup_non_overlap_test_rows": int(dedup_mask.sum()),
        "dedup_non_overlap_test_normal_rows": int(((y_test == 0) & dedup_mask).sum()),
        "dedup_non_overlap_test_attack_rows": int(((y_test == 1) & dedup_mask).sum()),
        "raw_feature_count": int(len(FEATURE_COLS)),
        "numeric_feature_count": int(len(NUMERIC_COLS)),
        "categorical_feature_count": int(len(CATEGORICAL_COLS)),
        "train_attack_cat_counts": train_df[ATTACK_CAT_COL].value_counts().to_dict(),
        "test_attack_cat_counts": test_df[ATTACK_CAT_COL].value_counts().to_dict(),
    }

    return DatasetSplit(
        X_train_normal=X_train_normal,
        X_val_normal=X_val_normal,
        X_val_mixed=X_val_mixed,
        y_val_mixed=y_val_mixed,
        attack_cat_val_mixed=attack_cat_val_mixed,
        X_test=X_test,
        y_test=y_test,
        attack_cat_test=attack_cat_test,
        dedup_non_overlap_mask=dedup_mask,
        metadata=metadata,
    )
