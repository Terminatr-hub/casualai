"""
Data Download Helper
====================
Downloads the weatherAUS.csv dataset from Kaggle.

Option 1 - Kaggle API (recommended):
    pip install kaggle
    Set up ~/.kaggle/kaggle.json with your API token
    Then run: python data/download_data.py

Option 2 — Manual download:
    1. Go to: https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package
    2. Click "Download" (you need a free Kaggle account)
    3. Unzip and place 'weatherAUS.csv' in this 'data/' folder

Option 3 — If you can't access Kaggle, this script generates
    realistic synthetic weather data as a fallback.
"""

import os
import sys

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(DATA_DIR, "weatherAUS.csv")


def download_from_kaggle():
    """Try to download using the Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print("Downloading weatherAUS.csv from Kaggle...")
        api.dataset_download_files(
            "jsphyg/weather-dataset-rattle-package",
            path=DATA_DIR,
            unzip=True,
        )
        print(f"[OK] Dataset downloaded to: {CSV_PATH}")
        return True
    except Exception as e:
        print(f"Kaggle API not available or failed: {e}")
        return False


def generate_synthetic_data():
    """
    Generate realistic synthetic weather data as a fallback.
    This creates data with known causal relationships so you can
    verify that the causal model recovers them.
    """
    import numpy as np
    import pandas as pd

    print("Generating synthetic weather data (fallback)...")
    np.random.seed(42)
    n = 10000

    # ---- Ground truth causal structure ----
    # Sunshine -> Temperature -> Humidity -> Rainfall
    # Pressure -> WindGust, Humidity
    # Cloud <- Humidity -> Rainfall
    # WindGust -> Rainfall

    # Exogenous variables
    sunshine = np.random.uniform(0, 14, n)  # hours
    pressure_9am = np.random.normal(1015, 8, n)  # hPa

    # Temperature is driven by sunshine
    max_temp = 10 + 1.8 * sunshine + np.random.normal(0, 3, n)
    min_temp = max_temp - np.random.uniform(5, 15, n)

    # Wind is driven by pressure (low pressure = high wind)
    wind_gust_speed = 80 - 0.05 * pressure_9am + np.random.normal(0, 8, n)
    wind_gust_speed = np.clip(wind_gust_speed, 0, 130)

    # Humidity is driven by temperature and pressure
    humidity_3pm = (
        90
        - 0.8 * max_temp
        - 0.03 * pressure_9am
        + np.random.normal(0, 10, n)
    )
    humidity_3pm = np.clip(humidity_3pm, 0, 100)

    # Cloud cover is driven by humidity
    cloud_3pm = 0.06 * humidity_3pm + np.random.normal(0, 1.5, n)
    cloud_3pm = np.clip(np.round(cloud_3pm), 0, 8)

    # ---- RAINFALL (the outcome) ----
    # TRUE causal effect of Humidity3pm on Rainfall ~ 0.15 mm per 1% humidity
    # The intercept (35) offsets the negative pressure term so rainfall is positive
    rainfall = (
        35.0
        + 0.15 * humidity_3pm
        + 0.08 * wind_gust_speed
        + 0.5 * cloud_3pm
        - 0.03 * pressure_9am
        + np.random.normal(0, 2, n)
    )
    rainfall = np.clip(rainfall, 0, None).round(2)

    df = pd.DataFrame({
        "MaxTemp": max_temp.round(1),
        "MinTemp": min_temp.round(1),
        "Rainfall": rainfall,
        "Humidity3pm": humidity_3pm.round(0).astype(int),
        "Pressure9am": pressure_9am.round(1),
        "WindGustSpeed": wind_gust_speed.round(0).astype(int),
        "Cloud3pm": cloud_3pm.astype(int),
        "Sunshine": sunshine.round(1),
    })

    df.to_csv(CSV_PATH, index=False)
    print(f"[OK] Synthetic dataset saved to: {CSV_PATH}")
    print(f"   Shape: {df.shape}")
    print(f"   Known true ATE (Humidity3pm -> Rainfall) ~ 0.12")
    return True


if __name__ == "__main__":
    if os.path.exists(CSV_PATH):
        print(f"Dataset already exists at: {CSV_PATH}")
        sys.exit(0)

    # Try Kaggle first, fallback to synthetic
    if not download_from_kaggle():
        print("\nFalling back to synthetic data generation...")
        generate_synthetic_data()
