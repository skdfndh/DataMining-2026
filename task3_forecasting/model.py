"""Preprocessing, residual-ridge forecasting, and evaluation for task 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from common.metrics import regression_metrics

DATE_COLUMN = "date"
TIMESTAMP_COLUMN = "_timestamp"
TARGET_COLUMN = "CO2 (ppm)"
SENTINEL_THRESHOLD = -9990.0
DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def clean_weather_frame(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, de-duplicate, sort, and mark sentinel weather readings as missing."""

    if DATE_COLUMN not in frame.columns:
        raise ValueError(f"weather data must contain a '{DATE_COLUMN}' column")
    if target_column not in frame.columns:
        raise ValueError(f"weather data must contain the target column '{target_column}'")
    if frame.empty:
        raise ValueError("weather data must not be empty")

    work = frame.copy()
    timestamps = pd.to_datetime(work[DATE_COLUMN], errors="raise")
    if timestamps.isna().any():
        raise ValueError("气象数据存在空时间戳")
    work[TIMESTAMP_COLUMN] = timestamps
    work = work.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)

    duplicate_mask = work[TIMESTAMP_COLUMN].duplicated(keep="first")
    duplicates_removed = int(duplicate_mask.sum())
    work = work.loc[~duplicate_mask].reset_index(drop=True)

    feature_names = [
        column for column in work.columns if column not in (DATE_COLUMN, TIMESTAMP_COLUMN)
    ]
    if not feature_names:
        raise ValueError("weather data must contain numeric feature columns")

    for column in feature_names:
        work[column] = pd.to_numeric(work[column], errors="raise").astype(float)

    sentinel_masks = work[feature_names] <= SENTINEL_THRESHOLD
    sentinel_counts = {
        column: int(sentinel_masks[column].sum())
        for column in feature_names
        if int(sentinel_masks[column].sum()) > 0
    }
    work[feature_names] = work[feature_names].mask(sentinel_masks)

    missing_counts = {
        column: int(work[column].isna().sum())
        for column in feature_names
        if int(work[column].isna().sum()) > 0
    }
    report: dict[str, Any] = {
        "raw_rows": int(len(frame)),
        "cleaned_rows": int(len(work)),
        "duplicate_timestamps_removed": duplicates_removed,
        "sentinel_counts_replaced_by_nan": sentinel_counts,
        "missing_counts_after_cleaning": missing_counts,
        "n_features": int(len(feature_names)),
        "feature_names": feature_names,
        "target_column": target_column,
        "start_timestamp": str(work[TIMESTAMP_COLUMN].iloc[0]),
        "end_timestamp": str(work[TIMESTAMP_COLUMN].iloc[-1]),
    }
    return work, report


def chronological_split(n_rows: int, train_ratio: float = 0.8) -> int:
    """Return the number of leading rows assigned to training."""

    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must lie strictly between 0 and 1")
    n_train = int(np.floor(n_rows * train_ratio))
    if n_train < 1 or n_train >= n_rows:
        raise ValueError("chronological split must leave at least one train and one test row")
    return n_train


@dataclass
class WeatherPreprocessor:
    """Training-only median imputation followed by z-score standardization."""

    feature_names: list[str]
    medians_: np.ndarray
    means_: np.ndarray
    scales_: np.ndarray
    target_index_: int

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        feature_names: Iterable[str] | None = None,
        target_column: str = TARGET_COLUMN,
    ) -> "WeatherPreprocessor":
        names = (
            list(feature_names)
            if feature_names is not None
            else [c for c in frame.columns if c not in (DATE_COLUMN, TIMESTAMP_COLUMN)]
        )
        if target_column not in names:
            raise ValueError(f"target column '{target_column}' is not a feature")
        raw = frame[names].to_numpy(dtype=float)
        if np.isinf(raw).any():
            raise ValueError("weather features contain infinite values")
        medians = np.nanmedian(raw, axis=0)
        if np.isnan(medians).any():
            raise ValueError("a weather feature is entirely missing in the fitting rows")

        filled = np.where(np.isnan(raw), medians, raw)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0, ddof=0)
        scales = np.where(stds > 1e-12, stds, 1.0)
        return cls(
            feature_names=names,
            medians_=medians,
            means_=means,
            scales_=scales,
            target_index_=names.index(target_column),
        )

    def _to_matrix(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(data, pd.DataFrame):
            raw = data[self.feature_names].to_numpy(dtype=float)
        else:
            raw = np.asarray(data, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected a 2-D matrix with {len(self.feature_names)} feature columns"
            )
        if np.isinf(raw).any():
            raise ValueError("weather features contain infinite values")
        return raw

    def impute_raw(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        raw = self._to_matrix(data)
        return np.where(np.isnan(raw), self.medians_, raw)

    def transform(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        filled = self.impute_raw(data)
        return (filled - self.means_) / self.scales_


@dataclass
class WindowBatch:
    """Sliding-window regression examples aligned to their target timestamps."""

    X: np.ndarray
    y: np.ndarray
    co2_last: np.ndarray
    target_indices: np.ndarray
    timestamps: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.y.size)

    @property
    def delta(self) -> np.ndarray:
        return self.y - self.co2_last


def make_windows(
    standardized: np.ndarray,
    imputed_raw: np.ndarray,
    target_raw: np.ndarray,
    timestamps: np.ndarray,
    *,
    target_index: int,
    first_target: int,
    last_target: int,
    lookback: int,
) -> WindowBatch:
    """Build all valid lookback windows whose target lies in the requested interval."""

    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    standardized = np.asarray(standardized, dtype=float)
    imputed_raw = np.asarray(imputed_raw, dtype=float)
    target_raw = np.asarray(target_raw, dtype=float)
    timestamps_array = np.asarray(timestamps)
    n_rows, n_features = standardized.shape
    if imputed_raw.shape != (n_rows, n_features):
        raise ValueError("imputed_raw shape does not match standardized features")
    if target_raw.shape != (n_rows,) or timestamps_array.shape[0] != n_rows:
        raise ValueError("target or timestamp length does not match feature rows")
    if not 0 <= target_index < n_features:
        raise ValueError("target_index is outside the feature matrix")
    if first_target < lookback or last_target >= n_rows or first_target > last_target:
        raise ValueError("invalid target interval for the requested lookback")

    indices = np.arange(first_target, last_target + 1)
    valid = np.isfinite(target_raw[indices])
    if np.issubdtype(timestamps_array.dtype, np.datetime64):
        # 包括最后一个输入到预测目标的间隔，避免跨缺测段拼出虚假的两小时窗口。
        breaks = np.diff(timestamps_array) != np.timedelta64(10, "m")
        segment = np.r_[0, np.cumsum(breaks)]
        valid &= segment[indices] == segment[indices - lookback]
    index_array = indices[valid]
    if not index_array.size:
        raise ValueError("no valid supervised windows were produced")

    windows = np.lib.stride_tricks.sliding_window_view(standardized, lookback, axis=0)
    features = windows.swapaxes(1, 2)[index_array - lookback]
    return WindowBatch(
        X=features.reshape(len(index_array), -1),
        y=target_raw[index_array],
        co2_last=imputed_raw[index_array - 1, target_index],
        target_indices=index_array,
        timestamps=timestamps_array[index_array],
    )


@dataclass
class RidgeDeltaRegressor:
    """Ridge regression on the CO2 change from the previous observation."""

    alpha: float = 10.0
    coefficients_: np.ndarray | None = None

    def fit(self, X: np.ndarray, delta: np.ndarray) -> "RidgeDeltaRegressor":
        matrix = np.asarray(X, dtype=float)
        target = np.asarray(delta, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("X must be a non-empty 2-D matrix")
        if target.shape != (matrix.shape[0],) or not np.isfinite(target).all():
            raise ValueError("delta must be finite and match the number of rows in X")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")

        design = np.column_stack([np.ones(matrix.shape[0]), matrix])
        gram = design.T @ design
        penalty = np.eye(design.shape[1]) * float(self.alpha)
        penalty[0, 0] = 0.0  # The intercept is not penalized.
        self.coefficients_ = np.linalg.solve(gram + penalty, design.T @ target)
        return self

    def _check_fitted(self) -> np.ndarray:
        if self.coefficients_ is None:
            raise RuntimeError("model has not been fitted")
        return self.coefficients_

    def predict_delta(self, X: np.ndarray) -> np.ndarray:
        coefficients = self._check_fitted()
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != coefficients.size - 1:
            raise ValueError("X has a different feature count from the fitted model")
        return coefficients[0] + matrix @ coefficients[1:]

    def predict(self, X: np.ndarray, co2_last: np.ndarray) -> np.ndarray:
        previous = np.asarray(co2_last, dtype=float)
        if previous.shape != (np.asarray(X).shape[0],):
            raise ValueError("co2_last must match the number of rows in X")
        return previous + self.predict_delta(X)


@dataclass
class RidgeTargetRegressor:
    """Direct ridge baseline on the standardized CO2 level."""

    alpha: float = 10.0
    coefficients_: np.ndarray | None = None
    target_mean_: float = 0.0
    target_scale_: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeTargetRegressor":
        matrix = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            raise ValueError("X must be a non-empty 2-D matrix")
        if target.shape != (matrix.shape[0],) or not np.isfinite(target).all():
            raise ValueError("y must be finite and match the number of rows in X")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.target_mean_ = float(target.mean())
        target_std = float(target.std(ddof=0))
        self.target_scale_ = target_std if target_std > 1e-12 else 1.0
        standardized_target = (target - self.target_mean_) / self.target_scale_
        design = np.column_stack([np.ones(matrix.shape[0]), matrix])
        gram = design.T @ design
        penalty = np.eye(design.shape[1]) * float(self.alpha)
        penalty[0, 0] = 0.0
        self.coefficients_ = np.linalg.solve(
            gram + penalty, design.T @ standardized_target
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coefficients_ is None:
            raise RuntimeError("model has not been fitted")
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != self.coefficients_.size - 1:
            raise ValueError("X has a different feature count from the fitted model")
        standardized_prediction = self.coefficients_[0] + matrix @ self.coefficients_[1:]
        return standardized_prediction * self.target_scale_ + self.target_mean_


def _rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - truth) ** 2)))


def select_delta_alpha(
    fit_batch: WindowBatch,
    validation_batch: WindowBatch,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
) -> tuple[float, list[dict[str, float]]]:
    candidates: list[dict[str, float]] = []
    for alpha in alphas:
        model = RidgeDeltaRegressor(alpha=float(alpha)).fit(fit_batch.X, fit_batch.delta)
        prediction = model.predict(validation_batch.X, validation_batch.co2_last)
        candidates.append(
            {
                "alpha": float(alpha),
                "validation_rmse_ppm": _rmse(validation_batch.y, prediction),
            }
        )
    if not candidates:
        raise ValueError("at least one regularization value is required")
    best = min(candidates, key=lambda item: (item["validation_rmse_ppm"], item["alpha"]))
    return float(best["alpha"]), candidates


def select_direct_alpha(
    fit_batch: WindowBatch,
    validation_batch: WindowBatch,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
) -> tuple[float, list[dict[str, float]]]:
    candidates: list[dict[str, float]] = []
    for alpha in alphas:
        model = RidgeTargetRegressor(alpha=float(alpha)).fit(fit_batch.X, fit_batch.y)
        prediction = model.predict(validation_batch.X)
        candidates.append(
            {
                "alpha": float(alpha),
                "validation_rmse_ppm": _rmse(validation_batch.y, prediction),
            }
        )
    if not candidates:
        raise ValueError("at least one regularization value is required")
    best = min(candidates, key=lambda item: (item["validation_rmse_ppm"], item["alpha"]))
    return float(best["alpha"]), candidates


def train_and_evaluate(
    raw_frame: pd.DataFrame,
    *,
    train_ratio: float = 0.8,
    inner_validation_ratio: float = 0.2,
    lookback: int = 12,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run leakage-aware training, validation, final fitting, and test evaluation."""

    alpha_grid = tuple(float(alpha) for alpha in alphas)
    if not alpha_grid:
        raise ValueError("alphas must not be empty")
    if not 0.0 < inner_validation_ratio < 0.5:
        raise ValueError("inner_validation_ratio must lie between 0 and 0.5")

    cleaned, data_report = clean_weather_frame(raw_frame)
    n_rows = len(cleaned)
    n_train = chronological_split(n_rows, train_ratio)
    if n_train <= lookback + 4:
        raise ValueError("training split is too short for the requested lookback")

    feature_names = list(data_report["feature_names"])
    target_index = feature_names.index(TARGET_COLUMN)
    raw_target = cleaned[TARGET_COLUMN].to_numpy(dtype=float)
    timestamps = cleaned[TIMESTAMP_COLUMN].to_numpy()
    n_fit = max(lookback + 1, int(np.floor(n_train * (1.0 - inner_validation_ratio))))
    if n_fit >= n_train - 1:
        raise ValueError("not enough training rows for chronological validation")

    # Hyper-parameter selection uses a scaler fitted only on the inner-fit rows.
    selection_scaler = WeatherPreprocessor.fit(cleaned.iloc[:n_fit], feature_names)
    selection_z = selection_scaler.transform(cleaned)
    selection_imputed = selection_scaler.impute_raw(cleaned)
    fit_batch = make_windows(
        selection_z,
        selection_imputed,
        raw_target,
        timestamps,
        target_index=target_index,
        first_target=lookback,
        last_target=n_fit - 1,
        lookback=lookback,
    )
    validation_batch = make_windows(
        selection_z,
        selection_imputed,
        raw_target,
        timestamps,
        target_index=target_index,
        first_target=n_fit,
        last_target=n_train - 1,
        lookback=lookback,
    )
    selected_alpha, delta_candidates = select_delta_alpha(
        fit_batch, validation_batch, alpha_grid
    )
    direct_alpha, direct_candidates = select_direct_alpha(
        fit_batch, validation_batch, alpha_grid
    )

    # Final preprocessing statistics are estimated from the outer training split only.
    preprocessor = WeatherPreprocessor.fit(cleaned.iloc[:n_train], feature_names)
    standardized = preprocessor.transform(cleaned)
    imputed = preprocessor.impute_raw(cleaned)
    train_batch = make_windows(
        standardized,
        imputed,
        raw_target,
        timestamps,
        target_index=target_index,
        first_target=lookback,
        last_target=n_train - 1,
        lookback=lookback,
    )
    test_batch = make_windows(
        standardized,
        imputed,
        raw_target,
        timestamps,
        target_index=target_index,
        first_target=n_train,
        last_target=n_rows - 1,
        lookback=lookback,
    )
    if train_batch.target_indices.max() > n_train - 1:
        raise AssertionError("a training window leaked beyond the training split")
    if test_batch.target_indices.min() < n_train:
        raise AssertionError("a test window overlaps the training split")

    delta_model = RidgeDeltaRegressor(alpha=selected_alpha).fit(
        train_batch.X, train_batch.delta
    )
    direct_model = RidgeTargetRegressor(alpha=direct_alpha).fit(
        train_batch.X, train_batch.y
    )
    predicted_delta = delta_model.predict(test_batch.X, test_batch.co2_last)
    predicted_direct = direct_model.predict(test_batch.X)
    predicted_persistence = test_batch.co2_last

    test_metrics = {
        "primary_delta_ridge": regression_metrics(test_batch.y, predicted_delta),
        "baseline_persistence": regression_metrics(test_batch.y, predicted_persistence),
        "baseline_direct_ridge": regression_metrics(test_batch.y, predicted_direct),
    }
    selected_validation_rmse = next(
        item["validation_rmse_ppm"]
        for item in delta_candidates
        if item["alpha"] == selected_alpha
    )
    direct_validation_rmse = next(
        item["validation_rmse_ppm"]
        for item in direct_candidates
        if item["alpha"] == direct_alpha
    )

    prediction_frame = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(test_batch.timestamps).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "actual_co2_ppm": test_batch.y,
            "predicted_delta_ridge_ppm": predicted_delta,
            "persistence_ppm": predicted_persistence,
            "direct_ridge_ppm": predicted_direct,
            "residual_ppm": predicted_delta - test_batch.y,
            "absolute_error_ppm": np.abs(predicted_delta - test_batch.y),
        }
    )
    results: dict[str, Any] = {
        "task": "task3_forecasting",
        "dataset": {
            **data_report,
            "n_train_rows": int(n_train),
            "n_test_rows": int(n_rows - n_train),
            "train_ratio": float(train_ratio),
        },
        "windowing": {
            "lookback_steps": int(lookback),
            "lookback_minutes": int(lookback * 10),
            "input_dimensions": int(len(feature_names) * lookback),
            "target": TARGET_COLUMN,
            "n_train_windows": int(train_batch.n_samples),
            "n_test_windows": int(test_batch.n_samples),
            "nonstandard_intervals": int(np.count_nonzero(np.diff(timestamps) != np.timedelta64(10, "m"))),
            "test_windows_excluded_for_gaps": int(np.isfinite(raw_target[n_train:]).sum() - test_batch.n_samples),
            "first_test_target_timestamp": str(
                pd.Timestamp(test_batch.timestamps[0])
            ),
            "last_test_target_timestamp": str(
                pd.Timestamp(test_batch.timestamps[-1])
            ),
        },
        "model": {
            "name": "Residual Ridge Regression (CO2 delta)",
            "description": (
                "Predict CO2(t+1) as CO2(t) plus a ridge-linear function of the "
                "standardized 12 x 21 lagged window."
            ),
            "alpha_grid": list(alpha_grid),
            "selected_alpha": float(selected_alpha),
            "selected_validation_rmse_ppm": float(selected_validation_rmse),
            "validation_candidates": delta_candidates,
            "direct_ridge_baseline_alpha": float(direct_alpha),
            "direct_ridge_validation_rmse_ppm": float(direct_validation_rmse),
            "direct_ridge_validation_candidates": direct_candidates,
            "n_inner_fit_windows": int(fit_batch.n_samples),
            "n_inner_validation_windows": int(validation_batch.n_samples),
            "fit_rows_for_validation": int(n_fit),
            "fit_rows_for_final_model": int(n_train),
        },
        "metrics": test_metrics,
        "protocol": {
            "split": "strictly chronological, no shuffling",
            "imputation": "training-split median; sentinel values <= -9990 treated as missing",
            "scaling": "z-score fitted on training rows only",
            "hyperparameter_selection": (
                "last 20% of the outer training rows, separated by target index"
            ),
            "test_labels_used_for_tuning": False,
        },
    }
    return results, prediction_frame


def run_forecasting(
    weather_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    lookback: int = 12,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """Execute task 3 and persist machine-readable metrics and predictions."""

    source = Path(weather_path)
    if not source.is_file():
        raise FileNotFoundError(f"weather data not found: {source}")
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_frame = pd.read_csv(source)
    results, predictions = train_and_evaluate(
        raw_frame,
        train_ratio=train_ratio,
        lookback=lookback,
        alphas=alphas,
    )
    import json

    (target_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    predictions.to_csv(
        target_dir / "predictions.csv", index=False, float_format="%.6f"
    )
    return results
