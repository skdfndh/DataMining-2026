import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from task4_thyroid.model import (
    KNNAnomalyDetector,
    MahalanobisAnomalyDetector,
    RobustGaussianAnomalyDetector,
    _robust_location_scale,
    run_thyroid,
)


class RobustDetectorTests(unittest.TestCase):
    def test_knn_blocks_exclude_only_the_training_row(self) -> None:
        data = np.arange(270, dtype=float).reshape(-1, 1)
        data[260] = data[0]
        model = KNNAnomalyDetector(k=3).fit(data)
        z = model.train_Z_.ravel()
        distances = np.abs(z[:, None] - z[None, :])
        np.testing.assert_allclose(model.score_samples(data), np.sort(distances)[:, :3].mean(1), atol=1e-7)
        np.fill_diagonal(distances, np.inf)
        np.testing.assert_allclose(model.train_scores_, np.sort(distances)[:, :3].mean(1), atol=1e-7)

    def test_robust_location_and_scale_use_mad(self) -> None:
        X = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [100.0, 5.0]])
        center, scale = _robust_location_scale(X)
        np.testing.assert_allclose(center, [1.5, 5.0])
        self.assertAlmostEqual(scale[0], 1.4826)
        self.assertGreater(scale[1], 0.0)

    def test_detector_flags_far_outlier_and_calibrates_on_training_scores(self) -> None:
        rng = np.random.default_rng(2026)
        train = rng.normal(size=(400, 6))
        detector = RobustGaussianAnomalyDetector(contamination=0.02).fit(train)
        self.assertAlmostEqual(
            detector.threshold_, np.quantile(detector.train_scores_, 0.98)
        )
        test = np.vstack([np.zeros((1, 6)), np.full((1, 6), 25.0)])
        scores = detector.score_samples(test)
        self.assertGreater(scores[1], scores[0] * 5.0)
        np.testing.assert_array_equal(detector.predict(test), [0, 1])
        contributions = detector.feature_contributions(test)
        np.testing.assert_allclose(
            np.sqrt(contributions.sum(axis=1)), scores, atol=1e-12
        )

    def test_contamination_must_be_a_valid_quantile(self) -> None:
        with self.assertRaises(ValueError):
            RobustGaussianAnomalyDetector(contamination=0.5)

    def test_baseline_detectors_return_finite_scores_and_predictions(self) -> None:
        rng = np.random.default_rng(7)
        train = rng.normal(size=(120, 4))
        test = rng.normal(size=(20, 4))
        test[0] = 10.0
        for detector in (
            MahalanobisAnomalyDetector(contamination=0.05),
            KNNAnomalyDetector(k=5, contamination=0.05),
        ):
            detector.fit(train)
            scores = detector.score_samples(test)
            predictions = detector.predict(test)
            self.assertEqual(scores.shape, (20,))
            self.assertEqual(predictions.shape, (20,))
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(predictions[0], 1)

    def test_detector_rejects_feature_count_mismatch(self) -> None:
        detector = RobustGaussianAnomalyDetector().fit(np.ones((10, 3)))
        with self.assertRaises(ValueError):
            detector.score_samples(np.ones((2, 4)))


class ThyroidEndToEndTests(unittest.TestCase):
    def test_run_thyroid_trains_only_on_normal_features_and_writes_outputs(self) -> None:
        rng = np.random.default_rng(42)
        feature_names = [f"feature_{index}" for index in range(1, 7)]
        train = pd.DataFrame(rng.normal(size=(160, 6)), columns=feature_names)
        normal_test = rng.normal(size=(120, 6))
        normal_test[0] = train.iloc[0].to_numpy()
        disease_test = rng.normal(loc=5.0, size=(20, 6))
        test_X = np.vstack([normal_test, disease_test])
        test = pd.DataFrame(test_X, columns=feature_names)
        test["label"] = [0] * len(normal_test) + [1] * len(disease_test)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "thyroid.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "thyroid/train-set.csv", train.to_csv(index=False).encode("utf-8")
                )
                archive.writestr(
                    "thyroid/test-set.csv", test.to_csv(index=False).encode("utf-8")
                )

            output = root / "out"
            results = run_thyroid(archive_path, output, contamination=0.05)
            predictions = pd.read_csv(output / "predictions.csv")
            saved = json.loads((output / "metrics.json").read_text(encoding="utf-8"))

            self.assertEqual(results["dataset"]["train_rows"], 160)
            self.assertEqual(results["dataset"]["test_rows"], 140)
            self.assertEqual(results["dataset"]["test_disease"], 20)
            self.assertEqual(results["feature_overlap"]["test_matching_rows"], 1)
            self.assertEqual(results["feature_overlap"]["test_matching_positive_rows"], 0)
            self.assertEqual(len(predictions), 140)
            self.assertTrue(saved["protocol"]["training_uses_only_normal_samples"])
            self.assertFalse(saved["protocol"]["test_labels_used_to_fit_or_set_threshold"])
            self.assertGreater(results["metrics"]["primary"]["ranking"]["roc_auc"], 0.95)


if __name__ == "__main__":
    unittest.main()
