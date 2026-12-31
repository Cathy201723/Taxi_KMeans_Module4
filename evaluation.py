
"""
Module: evaluation.py
Purpose: Evaluate K-Means cluster quality and
save charts and results.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def calculate_cluster_metrics(data, labels):
    """Calculate internal K-Means quality metrics."""

    number_of_clusters = len(set(labels))

    if number_of_clusters < 2:
        raise ValueError("At least two clusters are required.")

    if number_of_clusters >= len(data):
        raise ValueError("Each cluster must contain valid observations.")

    return {
        "silhouette_score": silhouette_score(data, labels),
        "davies_bouldin_index": davies_bouldin_score(data, labels),
        "calinski_harabasz_score": calinski_harabasz_score(data, labels)
    }


def save_evaluation_results(results, output_dir="outputs"):
    """Save cluster selection results to CSV."""

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv(folder / "cluster_evaluation.csv", index=False)

    return df


def plot_elbow(results, output_dir="outputs"):
    """Create the Elbow Method chart."""

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)

    plt.figure(figsize=(8, 5))
    plt.plot(df["k"], df["inertia"], marker="o")
    plt.title("Elbow Method for Optimal K")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(folder / "elbow_method.png")
    plt.close()


def plot_silhouette(results, output_dir="outputs"):
    """Plot silhouette scores for candidate K values."""

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)

    plt.figure(figsize=(8, 5))
    plt.plot(df["k"], df["silhouette_score"], marker="o")
    plt.title("Silhouette Score Comparison")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(folder / "silhouette_scores.png")
    plt.close()


def plot_clusters(data, labels, output_dir="outputs"):
    """Visualise clusters using the first two features."""

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        data.iloc[:, 0],
        data.iloc[:, 1],
        c=labels,
        cmap="viridis",
        alpha=0.5
    )

    plt.title("NYC Yellow Taxi K-Means Clusters")
    plt.xlabel(data.columns[0])
    plt.ylabel(data.columns[1])
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()

    plt.savefig(folder / "taxi_clusters.png")
    plt.close()

def compare_outlier_impact(
            data_with_outliers,
            scaled_with_outliers,
            data_without_outliers,
            scaled_without_outliers,
            n_clusters=3,
            output_dir="outputs"
    ):
        """Compare clustering with and without potential outliers."""

        from sklearn.cluster import KMeans

        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)

        scenarios = [
            ("Including potential outliers",
             data_with_outliers, scaled_with_outliers),
            ("Excluding potential outliers",
             data_without_outliers, scaled_without_outliers)
        ]

        metric_rows = []
        profile_rows = []

        for name, raw_data, scaled_data in scenarios:
            model = KMeans(
                n_clusters=n_clusters,
                random_state=42,
                n_init=10
            )

            labels = model.fit_predict(scaled_data)

            metrics = calculate_cluster_metrics(
                scaled_data, labels
            )

            metric_rows.append({
                "scenario": name,
                "records": len(raw_data),
                "clusters": n_clusters,
                **metrics
            })

            profile_data = raw_data.copy()
            profile_data["cluster"] = labels

            profiles = profile_data.groupby("cluster").agg(
                trip_count=("trip_distance", "size"),
                average_distance=("trip_distance", "mean"),
                average_fare=("fare_amount", "mean"),
                average_passengers=("passenger_count", "mean")
            ).reset_index()

            profiles.insert(0, "scenario", name)
            profile_rows.extend(profiles.to_dict("records"))

        metrics_df = pd.DataFrame(metric_rows)
        profiles_df = pd.DataFrame(profile_rows)

        metrics_df.to_csv(
            folder / "outlier_impact_metrics.csv",
            index=False
        )

        profiles_df.to_csv(
            folder / "outlier_impact_profiles.csv",
            index=False
        )

        return metrics_df, profiles_df
