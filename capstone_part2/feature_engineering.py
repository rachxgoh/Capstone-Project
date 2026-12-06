"""
Part 2 – Task 2: feature engineering with NumPy and pandas.

Takes the cleaned dataset from pipeline.py and adds ML-ready columns:

Time features
    hour, day_of_week (0 = Monday … 6 = Sunday), is_weekend,
    hour_sin / hour_cos and dow_sin / dow_cos (cyclical encodings),
    is_holiday (holiday flag spread to the whole day)
Weather features
    weather_<Condition> one-hot columns (one 0/1 column per weather_main value),
    is_precipitation, is_low_visibility, is_severe_weather
Scaled numbers
    temp_scaled (z-score), clouds_scaled (min-max 0–1)
Target
    congestion_category: Low / Medium / High / Severe, split at the quartiles
    of traffic_volume (data-driven).
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRECIPITATION_WEATHER = ["Rain", "Drizzle", "Thunderstorm", "Snow", "Squall"]
LOW_VISIBILITY_WEATHER = ["Mist", "Fog", "Haze", "Smoke"]
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]

CONGESTION_LABELS = ["Low", "Medium", "High", "Severe"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek          # 0 = Monday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Cyclical encoding: put hour and weekday on a circle so 23:00 sits next to
    # 00:00 and Sunday sits next to Monday.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # The holiday name is only written on the midnight row, so spread the flag
    # to every hour of that date.
    date = df["date_time"].dt.date
    holiday_dates = set(date[df["holiday"] != "No Holiday"])
    df["is_holiday"] = date.isin(holiday_dates).astype(int)
    logger.debug("Holiday flag: %d holiday dates found, %d rows flagged",
                 len(holiday_dates), int(df["is_holiday"].sum()))

    logger.info("Added time features: hour, day_of_week, is_weekend, hour_sin, hour_cos, "
                "dow_sin, dow_cos, is_holiday")
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, dummies], axis=1)
    logger.debug("One-hot weather columns created: %s", list(dummies.columns))

    df["is_precipitation"] = (
        df["weather_main"].isin(PRECIPITATION_WEATHER) | (df["rain_1h"] > 0) | (df["snow_1h"] > 0)
    ).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)

    logger.debug("Weather indicator counts: precipitation=%d, low_visibility=%d, severe=%d",
                 int(df["is_precipitation"].sum()), int(df["is_low_visibility"].sum()),
                 int(df["is_severe_weather"].sum()))
    logger.info("Added weather features: %d one-hot weather columns, is_precipitation, "
                "is_low_visibility, is_severe_weather", dummies.shape[1])
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # temp: z-score (mean 0, standard deviation 1).
    temp = df["temp"].to_numpy(dtype=float)
    temp_mean, temp_std = np.mean(temp), np.std(temp)
    df["temp_scaled"] = (temp - temp_mean) / temp_std
    logger.debug("temp z-score: mean=%.4f K, std=%.4f K", temp_mean, temp_std)

    # clouds_all: min-max scaling to the range 0–1.
    clouds = df["clouds_all"].to_numpy(dtype=float)
    c_min, c_max = np.min(clouds), np.max(clouds)
    df["clouds_scaled"] = (clouds - c_min) / (c_max - c_min)
    logger.debug("clouds_all min-max: min=%.1f, max=%.1f", c_min, c_max)

    logger.info("Added scaled features: temp_scaled (z-score), clouds_scaled (min-max 0–1)")
    return df


def add_congestion_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Data-driven target: split traffic_volume at its quartiles.
        Low     <= Q1
        Medium  >  Q1 and <= Q2 (median)
        High    >  Q2 and <= Q3
        Severe  >  Q3
    Each category therefore holds roughly a quarter of the rows.
    """
    df = df.copy()
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).to_numpy()
    logger.debug("Congestion quartile thresholds: Q1=%.1f, Q2=%.1f, Q3=%.1f", q1, q2, q3)

    bins = [-np.inf, q1, q2, q3, np.inf]
    df["congestion_category"] = pd.cut(df["traffic_volume"], bins=bins,
                                       labels=CONGESTION_LABELS, right=True).astype(str)

    counts = df["congestion_category"].value_counts().reindex(CONGESTION_LABELS)
    logger.info("Added congestion_category from traffic_volume quartiles: %s",
                ", ".join(f"{label}={int(n)}" for label, n in counts.items()))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run every feature step and log the dataset shape before and after."""
    logger.info("Feature engineering started: dataset shape before = %d rows x %d columns",
                df.shape[0], df.shape[1])
    df = add_time_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_category(df)
    logger.info("Feature engineering finished: dataset shape after = %d rows x %d columns",
                df.shape[0], df.shape[1])
    return df
