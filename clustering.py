"""
Module: clustering.py
Purpose: Determine a suitable number of clusters
and perform K-Means clustering.
"""

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def evaluate_cluster_options(data, k_values=range(2, 9)):
    """Calculate inertia and silhouette scores for candidate K values."""

    results = []

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(data)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette_score": silhouette_score(data, labels)
        })

    return results

def select_optimal_k(results):
    """Select K with the highest silhouette score."""

    if not results:
        raise ValueError("No cluster evaluation results supplied.")

    return max(
        results,
        key=lambda item: item["silhouette_score"]
    )["k"]

def perform_clustering(data, n_clusters):
    """Fit the final K-Means model and return its labels."""

    if n_clusters < 2 or n_clusters >= len(data):
        raise ValueError("Invalid number of clusters.")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(data)

    return model, labels