
"""
Module: test_clustering.py
Purpose: Unit test the actual application functions.
"""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_loader import load_taxi_data
from preprocessing import prepare_taxi_data
from clustering import (
    evaluate_cluster_options,
    select_optimal_k,
    perform_clustering
)
from evaluation import (
    calculate_cluster_metrics,
    save_evaluation_results
)


class TestTaxiApplication(unittest.TestCase):

    def setUp(self):
        """Create sample taxi records for repeatable testing."""

        self.taxi_data = pd.DataFrame({
            "trip_distance": [
                1.0, 1.2, 1.4, 1.6, 1.8,
                2.0, 2.2, 2.4, 2.6, 20.0
            ],
            "fare_amount": [
                5, 6, 7, 8, 9,
                10, 11, 12, 13, 150
            ],
            "passenger_count": [
                1, 1, 2, 2, 1,
                1, 2, 1, 2, 3
            ]
        })

        self.cluster_data = np.array([
            [0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
            [5.0, 5.0], [5.1, 5.0], [5.0, 5.1],
            [10.0, 10.0], [10.1, 10.0], [10.0, 10.1]
        ])

    def test_preprocessing_returns_scaled_data(self):
        """Check that preprocessing returns valid features."""

        cleaned, scaled, scaler, outliers = prepare_taxi_data(
            self.taxi_data,
            remove_iqr_outliers=False
        )

        self.assertGreater(len(cleaned), 0)
        self.assertEqual(scaled.shape, (len(cleaned), 3))
        self.assertIn("trip_distance", outliers)

    def test_outlier_detection(self):
        """Check that extreme taxi values are detected."""

        cleaned, scaled, scaler, outliers = prepare_taxi_data(
            self.taxi_data
        )

        self.assertGreater(
            outliers["trip_distance"]["outlier_count"], 0
        )
        self.assertLess(len(cleaned), len(self.taxi_data))

    def test_missing_columns_raise_error(self):
        """Check handling of missing required columns."""

        incomplete_data = pd.DataFrame({
            "trip_distance": [1, 2, 3]
        })

        with self.assertRaises(ValueError):
            prepare_taxi_data(incomplete_data)

    def test_cluster_options_are_evaluated(self):
        """Check candidate cluster evaluation."""

        results = evaluate_cluster_options(
            self.cluster_data,
            k_values=[2, 3]
        )

        self.assertEqual(len(results), 2)
        self.assertIn("silhouette_score", results[0])
        self.assertIn("inertia", results[0])

    def test_optimal_k_selection(self):
        """Check that the highest silhouette score is selected."""

        results = [
            {"k": 2, "silhouette_score": 0.50},
            {"k": 3, "silhouette_score": 0.75},
            {"k": 4, "silhouette_score": 0.60}
        ]

        self.assertEqual(select_optimal_k(results), 3)

    def test_kmeans_clustering(self):
        """Check that K-Means produces the expected labels."""

        model, labels = perform_clustering(
            self.cluster_data, 3
        )

        self.assertEqual(len(labels), len(self.cluster_data))
        self.assertEqual(len(set(labels)), 3)

    def test_invalid_cluster_count(self):
        """Check that invalid cluster counts are rejected."""

        with self.assertRaises(ValueError):
            perform_clustering(
                self.cluster_data,
                len(self.cluster_data)
            )

    def test_cluster_quality_metrics(self):
        """Check that all quality metrics are calculated."""

        model, labels = perform_clustering(
            self.cluster_data, 3
        )

        metrics = calculate_cluster_metrics(
            self.cluster_data, labels
        )

        self.assertIn("silhouette_score", metrics)
        self.assertIn("davies_bouldin_index", metrics)
        self.assertIn("calinski_harabasz_score", metrics)

    def test_evaluation_results_are_saved(self):
        """Check that evaluation results are exported to CSV."""

        results = [
            {
                "k": 2,
                "inertia": 20.5,
                "silhouette_score": 0.65
            }
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            save_evaluation_results(results, temp_dir)

            output_file = Path(temp_dir) / "cluster_evaluation.csv"

            self.assertTrue(output_file.exists())



    def test_local_dataset_fallback(self):
        """Test local backup when online sources are unavailable."""

        with tempfile.TemporaryDirectory() as temp_dir:
            local_file = Path(temp_dir) / "test_taxi.parquet"

            # Create a small local test dataset.
            self.taxi_data.to_parquet(local_file, index=False)

            # Disable both AWS and CloudFront access.
            with patch(
                    "data_loader.boto3.client",
                    side_effect=RuntimeError("AWS unavailable")
            ), patch(
                "data_loader.urlretrieve",
                side_effect=RuntimeError("Network disabled in test")
            ):
                loaded_data = load_taxi_data(
                    local_path=str(local_file),
                    sample_size=None
                )

            # Verify the local backup was actually loaded.
        self.assertEqual(len(loaded_data), len(self.taxi_data))
        self.assertIn("trip_distance", loaded_data.columns)
        self.assertEqual(
            loaded_data.attrs["source_name"],
            "Local Parquet backup"
        )

    if __name__ == "__main__":
        unittest.main(verbosity=2)