"""
Module: data_loader.py
Purpose: Retrieve NYC Yellow Taxi data directly from AWS S3,
with official TLC download and local backup alternatives.
"""

from pathlib import Path
from io import BytesIO
from urllib.request import urlretrieve

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "nyc-tlc"
OBJECT_KEY = "trip data/yellow_tripdata_2025-01.parquet"
AWS_REGION = "us-east-1"

TLC_DOWNLOAD_URL = (
    "https://d37ci6vzurychx.cloudfront.net/"
    "trip-data/yellow_tripdata_2025-01.parquet"
)

FEATURE_COLUMNS = [
    "trip_distance",
    "fare_amount",
    "passenger_count"
]


def read_and_sample(source, sample_size=20000, source_name="Unknown"):
    """Read Parquet data and select a reproducible sample."""

    df = pd.read_parquet(source, columns=FEATURE_COLUMNS)
    original_rows = len(df)

    if sample_size and original_rows > sample_size:
        df = df.sample(n=sample_size, random_state=42)

    df = df.reset_index(drop=True)
    df.attrs["source_rows"] = original_rows
    df.attrs["source_name"] = source_name

    return df


def load_taxi_data(
    local_path="data/yellow_tripdata_2025-01.parquet",
    sample_size=20000,
    prefer_local=False
):
    """Try direct AWS S3, official TLC download, then local backup."""

    local_file = Path(local_path)
    local_file.parent.mkdir(parents=True, exist_ok=True)

    if prefer_local and local_file.exists():
        return read_and_sample(
            local_file, sample_size, "Local Parquet backup"
        )

    # Try anonymous direct access to the AWS S3 object.
    try:
        print("Testing direct AWS S3 access...")

        s3 = boto3.client(
            "s3",
            region_name=AWS_REGION,
            config=Config(signature_version=UNSIGNED)
        )

        response = s3.get_object(
            Bucket=BUCKET,
            Key=OBJECT_KEY
        )

        df = read_and_sample(
            BytesIO(response["Body"].read()),
            sample_size,
            "Direct AWS S3 access"
        )

        print("SUCCESS: Data retrieved directly from AWS S3.")
        return df

    except Exception as error:
        print(f"Direct AWS S3 access unsuccessful: {error}")

    # Try the official TLC distribution source.
    try:
        print("Trying official NYC TLC CloudFront download...")

        urlretrieve(TLC_DOWNLOAD_URL, local_file)

        df = read_and_sample(
            local_file,
            sample_size,
            "Official NYC TLC CloudFront download"
        )

        print("Dataset downloaded successfully from TLC.")
        return df

    except Exception as error:
        print(f"TLC download unsuccessful: {error}")

    # Use an existing local backup as the final fallback.
    if local_file.exists():
        print("Using existing local Parquet backup.")

        return read_and_sample(
            local_file,
            sample_size,
            "Local Parquet backup"
        )

    raise RuntimeError(
        "Unable to retrieve the January 2025 taxi dataset."
    )
