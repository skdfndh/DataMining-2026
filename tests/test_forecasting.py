import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from task3_forecasting.model import (
    RidgeDeltaRegressor,
    WeatherPreprocessor,
    chronological_split,
    clean_weather_frame,
    make_windows,
    run_forecasting,
)


class WeatherPreprocessingTests(unittest.TestCase):
    def test_gap_inside_window_and_before_target(self) -> None:
        times = pd.date_range("2024-01-01", periods=9, freq="10min").delete(4)
        x = np.arange(16).reshape(8, 2)
        batch = make_windows(x, x, x[:, 0], times.to_numpy(), target_index=0,
                             first_target=2, last_target=7, lookback=2)
        np.testing.assert_array_equal(batch.target_indices, [2, 3, 6, 7])
        np.testing.assert_array_equal(batch.X[2], [8, 9, 10, 11])

    def test_empty_timestamp_is_invalid(self) -> None:
        with self.assertRaises(ValueError):
            clean_weather_frame(pd.DataFrame({"date": [None], "CO2 (ppm)": [410.0]}))

    def test_clean_sorts_deduplicates_and_replaces_sentinels(self) -> None:
        frame = pd.DataFrame(
            {
                "date": [
                    "2024-01-01 00:20",
                    "2024-01-01 00:00",
                    "2024-01-01 00:20",
                ],
                "p": [1002.0, 1000.0, 1002.0],
                "wind": [2.0, 3.0, 2.0],
                "CO2 (ppm)": [410.0, -9999.0, 410.0],
            }
        )
        cleaned, report = clean_weather_frame(frame)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report["duplicate_timestamps_removed"], 1)
        self.assertEqual(report["sentinel_counts_replaced_by_nan"], {"CO2 (ppm)": 1})
        self.assertTrue(pd.isna(cleaned.loc[0, "CO2 (ppm)"]))
        self.assertEqual(cleaned.loc[1, "p"], 1002.0)
        self.assertTrue(cleaned["_timestamp"].is_monotonic_increasing)

    def test_preprocessor_fits_training_statistics_only(self) -> None:
        train = pd.DataFrame(
            {
                "p": [1.0, 2.0, 3.0, np.nan],
                "wind": [5.0, 5.0, 5.0, 5.0],
                "CO2 (ppm)": [10.0, 20.0, 30.0, 40.0],
            }
        )
        preprocessor = WeatherPreprocessor.fit(train)
        np.testing.assert_allclose(preprocessor.medians_, [2.0, 5.0, 25.0])
        transformed_train = preprocessor.transform(train)
        np.testing.assert_allclose(transformed_train.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(transformed_train.std(axis=0)[[0, 2]], 1.0, atol=1e-12)
        self.assertEqual(transformed_train[:, 1].std(), 0.0)
        self.assertEqual(transformed_train[3, 0], (2.0 - 2.0) / preprocessor.scales_[0])
        self.assertEqual(preprocessor.scales_[1], 1.0)

        unseen = preprocessor.transform(pd.DataFrame({"p": [100.0], "wind": [5.0], "CO2 (ppm)": [25.0]}))
        self.assertGreater(unseen[0, 0], 50.0)
        np.testing.assert_allclose(preprocessor.means_, [2.0, 5.0, 25.0])

    def test_chronological_split_is_prefix_based(self) -> None:
        self.assertEqual(chronological_split(100, 0.8), 80)
        with self.assertRaises(ValueError):
            chronological_split(10, 1.0)


class WindowingAndModelTests(unittest.TestCase):
    def test_windows_align_inputs_targets_and_previous_co2(self) -> None:
        standardized = np.arange(16, dtype=float).reshape(8, 2)
        imputed_raw = np.column_stack(
            [np.arange(8, dtype=float), 400.0 + np.arange(8, dtype=float) * 2.0]
        )
        target_raw = 400.0 + np.arange(8, dtype=float) * 2.0
        target_raw[4] = np.nan
        timestamps = np.arange(8)
        batch = make_windows(
            standardized,
            imputed_raw,
            target_raw,
            timestamps,
            target_index=1,
            first_target=3,
            last_target=6,
            lookback=3,
        )
        np.testing.assert_array_equal(batch.target_indices, [3, 5, 6])
        np.testing.assert_allclose(batch.X[0], standardized[0:3].reshape(-1))
        np.testing.assert_allclose(batch.y, [406.0, 410.0, 412.0])
        np.testing.assert_allclose(batch.co2_last, [404.0, 408.0, 410.0])
        np.testing.assert_allclose(batch.delta, [2.0, 2.0, 2.0])

    def test_train_and_test_windows_use_disjoint_targets(self) -> None:
        n_rows, n_train, lookback = 10, 6, 3
        standardized = np.ones((n_rows, 1))
        imputed_raw = np.arange(n_rows, dtype=float).reshape(-1, 1)
        target_raw = np.arange(n_rows, dtype=float)
        timestamps = np.arange(n_rows)
        train = make_windows(
            standardized,
            imputed_raw,
            target_raw,
            timestamps,
            target_index=0,
            first_target=lookback,
            last_target=n_train - 1,
            lookback=lookback,
        )
        test = make_windows(
            standardized,
            imputed_raw,
            target_raw,
            timestamps,
            target_index=0,
            first_target=n_train,
            last_target=n_rows - 1,
            lookback=lookback,
        )
        self.assertEqual(set(train.target_indices).intersection(test.target_indices), set())
        self.assertTrue(np.all(train.target_indices < n_train))
        self.assertTrue(np.all(test.target_indices >= n_train))

    def test_ridge_delta_regressor_recovers_linear_delta(self) -> None:
        rng = np.random.default_rng(2026)
        X = rng.normal(size=(200, 3))
        true_delta = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.25
        model = RidgeDeltaRegressor(alpha=1e-8).fit(X, true_delta)
        co2_last = rng.uniform(400.0, 500.0, size=200)
        prediction = model.predict(X, co2_last)
        np.testing.assert_allclose(prediction - co2_last, true_delta, atol=1e-6)

    def test_ridge_requires_fitting(self) -> None:
        with self.assertRaises(RuntimeError):
            RidgeDeltaRegressor().predict(np.ones((2, 2)), np.ones(2))


class ForecastingEndToEndTests(unittest.TestCase):
    def test_run_forecasting_writes_reproducible_outputs(self) -> None:
        index = np.arange(120)
        co2 = 405.0 + 0.05 * index + 2.0 * np.sin(index / 8.0)
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=120, freq="10min").strftime(
                    "%Y/%m/%d %H:%M"
                ),
                "p (mbar)": 1000.0 + np.cos(index / 10.0),
                "T (degC)": 10.0 + np.sin(index / 12.0),
                "CO2 (ppm)": co2,
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "weather.csv"
            output = root / "out"
            frame.to_csv(source, index=False)
            results = run_forecasting(
                source,
                output,
                train_ratio=0.75,
                lookback=6,
                alphas=(0.1, 1.0, 10.0),
            )
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            predictions = pd.read_csv(output / "predictions.csv")

            self.assertEqual(results["windowing"]["n_test_windows"], 30)
            self.assertEqual(len(predictions), 30)
            self.assertEqual(metrics["task"], "task3_forecasting")
            self.assertTrue(np.isfinite(metrics["metrics"]["primary_delta_ridge"]["rmse"]))
            self.assertIn("timestamp", predictions.columns)
            self.assertTrue((output / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
