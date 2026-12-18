"""Leakage-safe preprocessing pipeline for UNSW-NB15 network flow features."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

from src.config import CATEGORICAL_COLS, EXCLUDED_COLS, FEATURE_COLS, NUMERIC_COLS


def log1p_non_negative(values: np.ndarray) -> np.ndarray:
    """Clip negative noise to zero and apply log1p to compress heavy-tailed flows."""
    arr = np.asarray(values, dtype=np.float64)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create the scikit-learn ColumnTransformer for numeric and categorical features."""
    num_cols = list(NUMERIC_COLS if numeric_cols is None else numeric_cols)
    cat_cols = list(CATEGORICAL_COLS if categorical_cols is None else categorical_cols)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "log1p",
                FunctionTransformer(
                    func=log1p_non_negative,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", MinMaxScaler(clip=False)),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


class NetworkTrafficPreprocessor:
    """Fit-on-normal-only preprocessor with strict validation and feature mapping."""

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
    ) -> None:
        self.numeric_cols: list[str] = list(
            NUMERIC_COLS if numeric_cols is None else numeric_cols
        )
        self.categorical_cols: list[str] = list(
            CATEGORICAL_COLS if categorical_cols is None else categorical_cols
        )
        self.feature_cols: list[str] = self.categorical_cols + self.numeric_cols
        self.transformer: ColumnTransformer = build_preprocessor(
            numeric_cols=self.numeric_cols,
            categorical_cols=self.categorical_cols,
        )
        self.is_fitted: bool = False
        self.processed_feature_names: list[str] = []

    def _validate_and_align_input(
        self, df: pd.DataFrame, *, strict_no_excluded: bool
    ) -> pd.DataFrame:
        """Validate required feature columns, coerce dtypes, and reject invalid values."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}")
        if df.empty:
            raise ValueError("Cannot process an empty DataFrame.")

        if strict_no_excluded:
            leaked = [col for col in EXCLUDED_COLS if col in df.columns]
            if leaked:
                raise ValueError(
                    f"Excluded columns {leaked} must not be passed to fit()."
                )

        missing = [col for col in self.feature_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        aligned = df[self.feature_cols].copy()

        for col in self.numeric_cols:
            aligned[col] = pd.to_numeric(aligned[col], errors="raise")

        num_arr = aligned[self.numeric_cols].to_numpy(dtype=np.float64)
        if np.isinf(num_arr).any():
            inf_cols = [
                col
                for idx, col in enumerate(self.numeric_cols)
                if np.isinf(num_arr[:, idx]).any()
            ]
            raise ValueError(f"Input contains infinite values in columns: {inf_cols}")

        for col in self.categorical_cols:
            aligned[col] = aligned[col].where(
                aligned[col].isna(), aligned[col].astype(str).str.strip()
            )

        return aligned

    @staticmethod
    def _validate_transformed_array(arr: np.ndarray) -> np.ndarray:
        """Verify transformed matrix is finite float32 2D array."""
        result = np.asarray(arr, dtype=np.float32)
        if result.ndim != 2:
            raise ValueError(f"Expected 2D array after transform, got shape {result.shape}")
        if not np.isfinite(result).all():
            raise ValueError("Transformed feature matrix contains NaN or infinite values.")
        return result

    def fit(self, X_train_normal: pd.DataFrame) -> "NetworkTrafficPreprocessor":
        """Fit numerical scaling and categorical encoding strictly on normal training data."""
        aligned = self._validate_and_align_input(
            X_train_normal, strict_no_excluded=True
        )
        self.transformer.fit(aligned)
        self.processed_feature_names = [
            str(name) for name in self.transformer.get_feature_names_out()
        ]
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform input features using the fitted preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before calling transform().")

        aligned = self._validate_and_align_input(X, strict_no_excluded=False)
        transformed = self.transformer.transform(aligned)
        return self._validate_transformed_array(transformed)

    def fit_transform(self, X_train_normal: pd.DataFrame) -> np.ndarray:
        """Fit on normal training data and return the transformed float32 matrix."""
        self.fit(X_train_normal)
        transformed = self.transform(X_train_normal)
        return transformed

    def get_original_feature_mapping(self) -> dict[str, list[int]]:
        """Map each original UNSW-NB15 feature name to its transformed column indices."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before reading feature map.")

        mapping: dict[str, list[int]] = {col: [] for col in self.feature_cols}
        ohe: OneHotEncoder = self.transformer.named_transformers_["cat"].named_steps[
            "encoder"
        ]

        # Numeric features appear first (1:1 order)
        for idx, col in enumerate(self.numeric_cols):
            mapping[col].append(idx)

        # Categorical one-hot features follow in encoder.categories_ order
        offset = len(self.numeric_cols)
        for col, categories in zip(self.categorical_cols, ohe.categories_):
            count = len(categories)
            mapping[col].extend(range(offset, offset + count))
            offset += count

        if offset != len(self.processed_feature_names):
            raise RuntimeError(
                f"Feature mapping length mismatch: {offset} vs {len(self.processed_feature_names)}"
            )
        return mapping

    def save(self, path: Path) -> Path:
        """Persist the fitted preprocessor to disk using joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted preprocessor.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Path) -> "NetworkTrafficPreprocessor":
        """Load a fitted NetworkTrafficPreprocessor from disk."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Preprocessor artifact not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls) or not obj.is_fitted:
            raise ValueError(f"Invalid or unfitted preprocessor artifact: {in_path}")
        return obj
