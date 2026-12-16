import math
import unittest

from common.metrics import (
    average_precision_score,
    binary_classification_metrics,
    regression_metrics,
    roc_auc_score,
    roc_curve_points,
)


class RegressionMetricTests(unittest.TestCase):
    def test_regression_metrics_match_manual_values(self) -> None:
        result = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["rmse"], math.sqrt(1.0 / 3.0))
        self.assertAlmostEqual(result["mae"], 1.0 / 3.0)
        self.assertAlmostEqual(result["r2"], 0.5)
        self.assertAlmostEqual(result["mape_percent"], (1.0 / 3.0) / 3.0 * 100.0)
        self.assertAlmostEqual(result["max_absolute_error"], 1.0)

    def test_regression_metrics_rejects_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            regression_metrics([1.0, 2.0], [1.0])


class ClassificationMetricTests(unittest.TestCase):
    def test_ranking_and_threshold_metrics(self) -> None:
        labels = [0, 1, 1, 0]
        scores = [0.1, 0.9, 0.4, 0.8]
        self.assertAlmostEqual(roc_auc_score(labels, scores), 0.75)
        self.assertAlmostEqual(average_precision_score(labels, scores), 5.0 / 6.0)

        result = binary_classification_metrics(labels, scores, 0.5)
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["specificity"], 0.5)
        self.assertAlmostEqual(result["f1"], 0.5)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.5)

    def test_tied_scores_use_average_ranks(self) -> None:
        self.assertAlmostEqual(roc_auc_score([0, 1], [0.5, 0.5]), 0.5)

    def test_roc_curve_spans_unit_square(self) -> None:
        fpr, tpr = roc_curve_points([0, 1, 0, 1], [0.1, 0.9, 0.8, 0.4])
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))
        self.assertTrue(set(fpr).issubset({0.0, 0.5, 1.0}))


if __name__ == "__main__":
    unittest.main()
