import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def generate_coastal_climate(n=3000):
    """
    Coastal Climate: High humidity baseline. Wind is the main driver.
    """
    np.random.seed(42)
    pressure = np.random.normal(1012, 10, n)
    # Ocean winds drive humidity up
    wind = 40 - 0.1 * pressure + np.random.normal(0, 5, n)
    wind = np.clip(wind, 0, 80)
    
    humidity = 60 + 0.4 * wind + np.random.normal(0, 8, n)
    humidity = np.clip(humidity, 0, 100)
    
    temp = np.random.normal(25, 4, n)
    cloud = np.clip(np.round(0.08 * humidity + np.random.normal(0, 1, n)), 0, 8)
    
    # Rainfall is heavily driven by Wind and Humidity
    rainfall = 10 + 0.3 * wind + 0.2 * humidity + np.random.normal(0, 5, n)
    rainfall = np.clip(rainfall, 0, None).round(2)
    
    df = pd.DataFrame({
        "MaxTemp": temp.round(1),
        "WindSpeed": wind.round(1),
        "Humidity": humidity.round(1),
        "CloudCover": cloud.astype(int),
        "Pressure": pressure.round(1),
        "Rainfall": rainfall
    })
    path = os.path.join(DATA_DIR, "example_coastal.csv")
    df.to_csv(path, index=False)
    print(f"Generated: {path}")

def generate_desert_climate(n=3000):
    """
    Desert Climate: Extreme heat, very low humidity, almost no rain.
    """
    np.random.seed(101)
    sunshine = np.random.normal(12, 2, n)
    sunshine = np.clip(sunshine, 0, 14)
    
    temp = 20 + 2.5 * sunshine + np.random.normal(0, 3, n)
    
    # Heat destroys humidity
    humidity = 40 - 0.8 * temp + np.random.normal(0, 5, n)
    humidity = np.clip(humidity, 0, 100)
    
    # Dust storms instead of rain (Wind)
    pressure = np.random.normal(1005, 5, n)
    wind = 50 - 0.2 * pressure + 0.5 * temp + np.random.normal(0, 8, n)
    wind = np.clip(wind, 0, 120)
    
    # Rain is rare, entirely reliant on anomalous humidity dips
    rainfall = 0.5 * humidity - 0.2 * temp + np.random.normal(-10, 5, n)
    rainfall = np.clip(rainfall, 0, None).round(2)
    
    df = pd.DataFrame({
        "Sunshine": sunshine.round(1),
        "MaxTemp": temp.round(1),
        "Humidity": humidity.round(1),
        "WindSpeed": wind.round(1),
        "Pressure": pressure.round(1),
        "Rainfall": rainfall
    })
    path = os.path.join(DATA_DIR, "example_desert.csv")
    df.to_csv(path, index=False)
    print(f"Generated: {path}")

if __name__ == "__main__":
    generate_coastal_climate()
    generate_desert_climate()
    print("Done generating examples.")
