"""Unsupervised anomaly detectors and evaluation for task 4."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

import numpy as np
import pandas as pd

from common.metrics import (
    average_precision_score,
    binary_classification_metrics,
    roc_auc_score,
)

MAD_TO_SIGMA = 1.4826
DEFAULT_FEATURE_NAMES = [f"feature_{index}" for index in range(1, 7)]


@dataclass
class ThyroidDataset:
    train_X: np.ndarray
    test_X: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    train_rows: int
    test_rows: int
    test_normal: int
    test_disease: int


def _validate_matrix(X: Any, name: str = "X") -> np.ndarray:
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return matrix


def _robust_location_scale(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute median and MAD scale with deterministic fallbacks for constant features."""

    center = np.median(X, axis=0)
    absolute_deviation = np.abs(X - center)
    mad = np.median(absolute_deviation, axis=0)
    scales = MAD_TO_SIGMA * mad

    q25, q75 = np.quantile(X, [0.25, 0.75], axis=0)
    iqr_scales = (q75 - q25) / 1.349
    scales = np.where(scales > 1e-12, scales, iqr_scales)
    standard_deviations = X.std(axis=0, ddof=0)
    scales = np.where(scales > 1e-12, scales, standard_deviations)
    scales = np.where(scales > 1e-12, scales, 1.0)
    return center, scales


@dataclass
class RobustGaussianAnomalyDetector:
    """Diagonal robust Gaussian model using median/MAD standardization."""

    contamination: float = 0.01
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    threshold_: float | None = None
    train_scores_: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.contamination < 0.5:
            raise ValueError("contamination must lie strictly between 0 and 0.5")

    def fit(self, X: Any) -> "RobustGaussianAnomalyDetector":
        matrix = _validate_matrix(X)
        self.center_, self.scale_ = _robust_location_scale(matrix)
        scores = self.score_samples(matrix)
        self.train_scores_ = scores
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def _check_fitted(self) -> tuple[np.ndarray, np.ndarray, float]:
        if self.center_ is None or self.scale_ is None or self.threshold_ is None:
            raise RuntimeError("model has not been fitted")
        return self.center_, self.scale_, self.threshold_

    def robust_standardize(self, X: Any) -> np.ndarray:
        matrix = _validate_matrix(X)
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("model has not been fitted")
        center, scale = self.center_, self.scale_
        if matrix.shape[1] != center.size:
            raise ValueError("X has a different feature count from the fitted model")
        return (matrix - center) / scale

    def feature_contributions(self, X: Any) -> np.ndarray:
        """Squared standardized deviations; their row-wise sum is score squared."""

        return self.robust_standardize(X) ** 2

    def score_samples(self, X: Any) -> np.ndarray:
        standardized = self.robust_standardize(X)
        return np.sqrt(np.sum(standardized**2, axis=1))

    def predict(self, X: Any) -> np.ndarray:
        _, _, threshold = self._check_fitted()
        return (self.score_samples(X) >= threshold).astype(int)


@dataclass
class MahalanobisAnomalyDetector:
    """Standard Gaussian Mahalanobis-distance baseline with covariance shrinkage."""

    contamination: float = 0.01
    shrinkage: float = 0.05
    mean_: np.ndarray | None = None
    inverse_covariance_: np.ndarray | None = None
    threshold_: float | None = None
    train_scores_: np.ndarray | None = None

    def fit(self, X: Any) -> "MahalanobisAnomalyDetector":
        matrix = _validate_matrix(X)
        if matrix.shape[1] < 1:
            raise ValueError("X must have features")
        self.mean_ = matrix.mean(axis=0)
        covariance = np.cov(matrix, rowvar=False, ddof=1)
        covariance = np.atleast_2d(covariance)
        diagonal = np.diag(np.diag(covariance))
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * diagonal
        covariance = covariance + np.eye(matrix.shape[1]) * 1e-8
        self.inverse_covariance_ = np.linalg.inv(covariance)
        scores = self.score_samples(matrix)
        self.train_scores_ = scores
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    def score_samples(self, X: Any) -> np.ndarray:
        matrix = _validate_matrix(X)
        if self.mean_ is None or self.inverse_covariance_ is None:
            raise RuntimeError("model has not been fitted")
        if matrix.shape[1] != self.mean_.size:
            raise ValueError("X has a different feature count from the fitted model")
        centered = matrix - self.mean_
        squared = np.einsum(
            "ij,jk,ik->i", centered, self.inverse_covariance_, centered
        )
        return np.sqrt(np.maximum(squared, 0.0))

    def predict(self, X: Any) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("model has not been fitted")
        return (self.score_samples(X) >= self.threshold_).astype(int)


@dataclass
class KNNAnomalyDetector:
    """Non-parametric baseline: distance to the k nearest normal training points."""

    k: int = 5
    contamination: float = 0.01
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    train_Z_: np.ndarray | None = None
    threshold_: float | None = None
    train_scores_: np.ndarray | None = None

    def fit(self, X: Any) -> "KNNAnomalyDetector":
        matrix = _validate_matrix(X)
        if self.k < 1 or self.k >= matrix.shape[0]:
            raise ValueError("k must be at least 1 and smaller than the training size")
        self.center_, self.scale_ = _robust_location_scale(matrix)
        self.train_Z_ = (matrix - self.center_) / self.scale_
        scores = self._neighbor_scores(self.train_Z_, exclude_self=True)
        self.train_scores_ = scores
        self.threshold_ = float(np.quantile(scores, 1.0 - self.contamination))
        return self

    @staticmethod
    def _pairwise_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        squared = (
            np.sum(left**2, axis=1)[:, None]
            + np.sum(right**2, axis=1)[None, :]
            - 2.0 * left @ right.T
        )
        return np.sqrt(np.maximum(squared, 0.0))

    def _neighbor_scores(self, queries: np.ndarray, *, exclude_self: bool) -> np.ndarray:
        # 分块计算避免保留整张距离矩阵。训练时仅排除自身，保留同值的其他样本。
        scores = np.empty(len(queries))
        for start in range(0, len(queries), 256):
            block = queries[start:start + 256]
            distances = self._pairwise_distances(block, self.train_Z_)
            if exclude_self:
                rows = np.arange(len(block))
                distances[rows, start + rows] = np.inf
            distances.partition(self.k - 1, axis=1)
            scores[start:start + len(block)] = distances[:, :self.k].mean(axis=1)
        return scores

    def score_samples(self, X: Any) -> np.ndarray:
        matrix = _validate_matrix(X)
        if self.center_ is None or self.scale_ is None or self.train_Z_ is None:
            raise RuntimeError("model has not been fitted")
        if matrix.shape[1] != self.center_.size:
            raise ValueError("X has a different feature count from the fitted model")
        standardized = (matrix - self.center_) / self.scale_
        return self._neighbor_scores(standardized, exclude_self=False)

    def predict(self, X: Any) -> np.ndarray:
        if self.threshold_ is None:
            raise RuntimeError("model has not been fitted")
        return (self.score_samples(X) >= self.threshold_).astype(int)


def load_thyroid_data(archive_path: str | Path) -> ThyroidDataset:
    """Read the train/test CSV files directly from the course ZIP archive."""

    source = Path(archive_path)
    if not source.is_file():
        raise FileNotFoundError(f"thyroid archive not found: {source}")

    with ZipFile(source) as archive:
        members = [
            name
            for name in archive.namelist()
            if not name.startswith("__MACOSX/") and name.lower().endswith(".csv")
        ]

        def locate(file_name: str) -> str:
            matches = [
                name for name in members if PurePosixPath(name).name == file_name
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected exactly one {file_name} in archive, found {len(matches)}"
                )
            return matches[0]

        with archive.open(locate("train-set.csv")) as stream:
            train_frame = pd.read_csv(stream)
        with archive.open(locate("test-set.csv")) as stream:
            test_frame = pd.read_csv(stream)

    label_column = next(
        (column for column in test_frame.columns if column.lower() == "label"), None
    )
    if label_column is None:
        raise ValueError("test-set.csv must contain a label column")
    train_features = [column for column in train_frame.columns if column.lower() != "label"]
    test_features = [column for column in test_frame.columns if column != label_column]
    if train_features != test_features:
        raise ValueError("train and test feature columns do not match")
    if len(train_features) != 6:
        raise ValueError(f"expected six thyroid features, found {len(train_features)}")

    try:
        train_X = train_frame[train_features].to_numpy(dtype=float)
        test_X = test_frame[test_features].to_numpy(dtype=float)
        y_test = test_frame[label_column].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("thyroid features and labels must be numeric") from error
    if not np.isfinite(train_X).all() or not np.isfinite(test_X).all():
        raise ValueError("thyroid features contain missing or infinite values")
    if not np.isfinite(y_test).all() or not set(np.unique(y_test)).issubset({0.0, 1.0}):
        raise ValueError("thyroid test labels must be binary 0/1 values")

    y_integer = y_test.astype(int)
    return ThyroidDataset(
        train_X=train_X,
        test_X=test_X,
        y_test=y_integer,
        feature_names=train_features,
        train_rows=int(train_X.shape[0]),
        test_rows=int(test_X.shape[0]),
        test_normal=int(np.sum(y_integer == 0)),
        test_disease=int(np.sum(y_integer == 1)),
    )


def _ranking_and_threshold_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    return {
        "ranking": {
            "roc_auc": float(roc_auc_score(y_true, scores)),
            "average_precision": float(average_precision_score(y_true, scores)),
        },
        "at_threshold": binary_classification_metrics(y_true, scores, threshold),
    }


def run_thyroid(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    contamination: float = 0.01,
    knn_k: int = 5,
) -> dict[str, Any]:
    """Fit only on normal training samples, then evaluate on the held-out test set."""

    dataset = load_thyroid_data(archive_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    primary = RobustGaussianAnomalyDetector(contamination=contamination).fit(
        dataset.train_X
    )
    primary_scores = primary.score_samples(dataset.test_X)
    primary_predictions = (primary_scores >= float(primary.threshold_)).astype(int)
    primary_metrics = _ranking_and_threshold_metrics(
        dataset.y_test, primary_scores, float(primary.threshold_)
    )

    mahalanobis = MahalanobisAnomalyDetector(contamination=contamination).fit(
        dataset.train_X
    )
    mahalanobis_scores = mahalanobis.score_samples(dataset.test_X)
    mahalanobis_metrics = _ranking_and_threshold_metrics(
        dataset.y_test, mahalanobis_scores, float(mahalanobis.threshold_)
    )

    knn = KNNAnomalyDetector(k=knn_k, contamination=contamination).fit(
        dataset.train_X
    )
    knn_scores = knn.score_samples(dataset.test_X)
    knn_metrics = _ranking_and_threshold_metrics(
        dataset.y_test, knn_scores, float(knn.threshold_)
    )

    # 六维数值相同不能证明样本身份相同，保留课程划分并另报未重合子集。
    seen = set(map(tuple, dataset.train_X))
    novel = np.array([tuple(row) not in seen for row in dataset.test_X])
    overlap = {
        "train_unique_vectors": len(seen),
        "test_matching_rows": int((~novel).sum()),
        "test_matching_positive_rows": int(dataset.y_test[~novel].sum()),
    }
    if np.unique(dataset.y_test[novel]).size == 2:
        overlap["unmatched_primary"] = _ranking_and_threshold_metrics(
            dataset.y_test[novel], primary_scores[novel], float(primary.threshold_)
        )

    sensitivity: list[dict[str, Any]] = []
    for assumed_contamination in (0.005, 0.01, 0.02, 0.03, 0.05):
        threshold = float(
            np.quantile(primary.train_scores_, 1.0 - assumed_contamination)
        )
        at_threshold = binary_classification_metrics(
            dataset.y_test, primary_scores, threshold
        )
        sensitivity.append(
            {
                "assumed_contamination": float(assumed_contamination),
                **at_threshold,
            }
        )

    standardized_test = primary.robust_standardize(dataset.test_X)
    absolute_z = np.abs(standardized_test)
    feature_profile: list[dict[str, Any]] = []
    for index, feature_name in enumerate(dataset.feature_names):
        feature_profile.append(
            {
                "feature": feature_name,
                "train_median": float(primary.center_[index]),
                "robust_scale": float(primary.scale_[index]),
                "normal_mean_abs_z": float(
                    absolute_z[dataset.y_test == 0, index].mean()
                ),
                "disease_mean_abs_z": float(
                    absolute_z[dataset.y_test == 1, index].mean()
                ),
                "mean_abs_z_difference_disease_minus_normal": float(
                    absolute_z[dataset.y_test == 1, index].mean()
                    - absolute_z[dataset.y_test == 0, index].mean()
                ),
            }
        )
    feature_profile_sorted = sorted(
        feature_profile,
        key=lambda item: item["mean_abs_z_difference_disease_minus_normal"],
        reverse=True,
    )

    top_indices = np.argmax(absolute_z, axis=1)
    top_features = [dataset.feature_names[index] for index in top_indices]
    top_absolute_z = absolute_z[np.arange(absolute_z.shape[0]), top_indices]
    predictions = pd.DataFrame(
        {
            "sample_id": np.arange(1, dataset.test_rows + 1, dtype=int),
            **{
                feature_name: dataset.test_X[:, index]
                for index, feature_name in enumerate(dataset.feature_names)
            },
            "anomaly_score": primary_scores,
            "predicted_label": primary_predictions,
            "true_label": dataset.y_test,
            "top_contributing_feature": top_features,
            "top_feature_abs_robust_z": top_absolute_z,
        }
    )

    results: dict[str, Any] = {
        "task": "task4_thyroid",
        "dataset": {
            "train_rows": dataset.train_rows,
            "test_rows": dataset.test_rows,
            "n_features": len(dataset.feature_names),
            "feature_names": dataset.feature_names,
            "test_normal": dataset.test_normal,
            "test_disease": dataset.test_disease,
            "test_disease_prevalence": float(
                dataset.test_disease / dataset.test_rows
            ),
        },
        "model": {
            "name": "Robust Diagonal Gaussian Anomaly Detector",
            "description": (
                "Median/MAD standardization followed by Euclidean norm of robust "
                "z-scores; threshold is a high quantile of training-normal scores."
            ),
            "contamination": float(contamination),
            "threshold": float(primary.threshold_),
            "center": [float(value) for value in primary.center_],
            "robust_scale": [float(value) for value in primary.scale_],
            "train_score_median": float(np.median(primary.train_scores_)),
            "train_score_q95": float(np.quantile(primary.train_scores_, 0.95)),
            "train_score_q99": float(np.quantile(primary.train_scores_, 0.99)),
        },
        "metrics": {
            "primary": primary_metrics,
            "comparison": {
                "standard_mahalanobis": mahalanobis_metrics,
                "knn_distance": knn_metrics,
            },
        },
        "threshold_sensitivity": sensitivity,
        "feature_overlap": overlap,
        "feature_profile_sorted_by_disease_shift": feature_profile_sorted,
        "protocol": {
            "training_uses_only_normal_samples": True,
            "test_labels_used_to_fit_or_set_threshold": False,
            "test_labels_used_only_for_evaluation": True,
            "knn_k_for_comparison": int(knn_k),
        },
    }
    (target_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    predictions.to_csv(target_dir / "predictions.csv", index=False, float_format="%.6f")
    return results
