"""
Main application: NYC Yellow Taxi K-Means Clustering
Module 4 - Nexford University

Runs data loading, preprocessing, cluster selection,
K-Means modelling, evaluation and outlier comparison.
"""
# THIRD-PARTY LIBRARIES
# Used for data manipulation, numerical processing and feature scaling.
import pandas as pd
from sklearn.preprocessing import StandardScaler
# PROJECT MODULES
# Import reusable functions developed for this application.
from data_loader import load_taxi_data

from preprocessing import prepare_taxi_data

from clustering import (
    evaluate_cluster_options,
    select_optimal_k,
    perform_clustering
)

from evaluation import (
    calculate_cluster_metrics,
    save_evaluation_results,
    plot_elbow,
    plot_silhouette,
    plot_clusters,
    compare_outlier_impact
)


def main():
    """Run the complete taxi clustering workflow."""

    print("=" * 60)
    print("NYC YELLOW TAXI K-MEANS CLUSTERING APPLICATION")
    print("=" * 60)

    # STEP 1: Load the dataset.
    raw_data = load_taxi_data()

    print(f"\nDataset source: {raw_data.attrs.get('source_name', 'Unknown')}")
    print(
        f"Full source rows: "
        f"{raw_data.attrs.get('source_rows', len(raw_data)):,}"
    )
    print(f"Records selected for analysis: {len(raw_data):,}")

    # STEP 2A: Keep potential IQR outliers for comparison.
    data_with_outliers, scaled_with_outliers, _, outliers = (
        prepare_taxi_data(
            raw_data,
            remove_iqr_outliers=False
        )
    )

    # STEP 2B: Remove potential IQR outliers.
    clean_data, scaled_data, scaler, _ = prepare_taxi_data(
        raw_data,
        remove_iqr_outliers=True
    )

    print("\nPREPROCESSING SUMMARY")
    print(
        f"Records including potential outliers: "
        f"{len(data_with_outliers):,}"
    )
    print(
        f"Records after IQR filtering: "
        f"{len(clean_data):,}"
    )

    print("\nOUTLIER ANALYSIS")

    for feature, details in outliers.items():
        print(
            f"{feature}: "
            f"{details['outlier_count']} potential outliers"
        )

    # STEP 3: Evaluate candidate cluster numbers.
    cluster_results = evaluate_cluster_options(
        scaled_data
    )

    print("\nCLUSTER SELECTION RESULTS")

    for result in cluster_results:
        print(
            f"K={result['k']}: "
            f"Inertia={result['inertia']:.2f}, "
            f"Silhouette={result['silhouette_score']:.4f}"
        )

    # STEP 4: Select the candidate with the highest
    # Silhouette Score.
    optimal_k = select_optimal_k(cluster_results)

    print(f"\nSuggested optimal K: {optimal_k}")

    # Apply the same scaling reference to both datasets.
    comparison_features = [
        "trip_distance",
        "fare_amount",
        "passenger_count"
    ]

    comparison_scaler = StandardScaler()

    scaled_with_outliers = comparison_scaler.fit_transform(
        data_with_outliers[comparison_features]
    )

    scaled_without_outliers = comparison_scaler.transform(
        clean_data[comparison_features]
    )
    # STEP 5: Compare the effect of outlier treatment.
    impact_metrics, impact_profiles = compare_outlier_impact(
        data_with_outliers,
        scaled_with_outliers,
        clean_data,
        scaled_without_outliers,
        n_clusters=optimal_k
    )

    print("\nOUTLIER IMPACT COMPARISON")
    print(impact_metrics.round(4).to_string(index=False))

    print("\nCOMPARATIVE CLUSTER PROFILES")
    print(impact_profiles.round(2).to_string(index=False))

    # STEP 6: Train the final K-Means model on
    # the outlier-filtered dataset.
    model, labels = perform_clustering(
        scaled_data,
        optimal_k
    )

    # STEP 7: Calculate final cluster quality metrics.
    metrics = calculate_cluster_metrics(
        scaled_data,
        labels
    )

    print("\nFINAL CLUSTER QUALITY")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # STEP 8: Save candidate evaluation results.
    save_evaluation_results(cluster_results)

    # STEP 9: Generate evaluation charts.
    plot_elbow(cluster_results)
    plot_silhouette(cluster_results)

    # STEP 10: Create the final cluster visualisation.
    plot_data = clean_data.reset_index(drop=True).copy()

    plot_clusters(plot_data, labels)

    # STEP 11: Export labelled taxi records.
    plot_data["cluster"] = labels

    plot_data.to_csv(
        "outputs/taxi_cluster_assignments.csv",
        index=False
    )

    # STEP 12: Create cluster profiles.
    profiles = plot_data.groupby("cluster").agg(
        trip_distance_mean=("trip_distance", "mean"),
        fare_amount_mean=("fare_amount", "mean"),
        passenger_count_mean=("passenger_count", "mean"),
        trip_count=("cluster", "size")
    )

    profiles.to_csv(
        "outputs/cluster_profiles.csv"
    )

    # STEP 13: Save final evaluation metrics.
    pd.DataFrame([metrics]).to_csv(
        "outputs/final_cluster_metrics.csv",
        index=False
    )

    print("\nFINAL CLUSTER PROFILES")
    print(profiles.round(2))

    print("\nAll results and charts saved in the outputs folder.")
    print("Application completed successfully.")


if __name__ == "__main__":
    main()
