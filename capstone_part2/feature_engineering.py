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
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRECIPITATION_WEATHER = ["Rain", "Drizzle", "Thunderstorm", "Snow", "Squall"]
LOW_VISIBILITY_WEATHER = ["Mist", "Fog", "Haze", "Smoke"]
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]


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


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run every feature step and log the dataset shape before and after."""
    logger.info("Feature engineering started: dataset shape before = %d rows x %d columns",
                df.shape[0], df.shape[1])
    df = add_time_features(df)
    df = add_weather_features(df)
    logger.info("Feature engineering finished: dataset shape after = %d rows x %d columns",
                df.shape[0], df.shape[1])
    return df
