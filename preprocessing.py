"""
Module: preprocessing.py
Purpose: Clean taxi data, identify potential outliers,
and standardise selected features for K-Means.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "trip_distance",
    "fare_amount",
    "passenger_count"
]

CONTINUOUS_FEATURES = [
    "trip_distance",
    "fare_amount"
]

def prepare_taxi_data(df, remove_iqr_outliers=True):
    """Clean, assess outliers and standardise taxi features."""

    missing = [col for col in FEATURES if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[FEATURES].copy()

    # Convert features to numeric and handle invalid values.
    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace([float("inf"), float("-inf")], float("nan"))
    data = data.dropna()

    # Apply basic validity checks.
    # Passenger count is discrete, so it is not IQR-filtered.
    data = data[
        (data["trip_distance"] > 0) &
        (data["trip_distance"] <= 100) &
        (data["fare_amount"] > 0) &
        (data["fare_amount"] <= 300) &
        (data["passenger_count"].between(1, 6))
    ].copy()

    if len(data) < 3:
        raise ValueError("Not enough valid records for clustering.")

    # Identify potential outliers in continuous features.
    outlier_summary = {}
    keep_mask = pd.Series(True, index=data.index)

    for col in CONTINUOUS_FEATURES:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        flagged = (data[col] < lower) | (data[col] > upper)

        outlier_summary[col] = {
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "outlier_count": int(flagged.sum())
        }

        if remove_iqr_outliers:
            keep_mask &= ~flagged

    # Retain or exclude flagged observations based on the setting.
    cleaned = data.loc[keep_mask].copy() if remove_iqr_outliers else data.copy()

    if len(cleaned) < 3:
        raise ValueError("Too few records remain after preprocessing.")

    # Standardise features before distance-based clustering.
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cleaned[FEATURES])

    return cleaned, scaled_data, scaler, outlier_summary