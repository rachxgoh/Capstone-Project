"""
Part 3 – Task 5: travel-time recommendation system (command line).

The data covers one road, so the system recommends WHEN to travel, not which
route. For a chosen day type and weather it:
    1. predicts the traffic volume for each hour with the champion regression
       model from MLflow (Task 1),
    2. checks the prediction against the historical average for the same day
       type and weather group,
    3. finds the quietest travel window within the hours you are willing to
       travel, and the busiest one to avoid,
    4. prints a plain-language recommendation.

Examples (run from the capstone_part3 folder):
    python recommender.py --day-type weekday
    python recommender.py --day-type weekend --weather Snow --earliest 8 --latest 18
    python recommender.py --day-type weekday --weather Rain --window 2

print() is used ONLY for the recommendation shown to the user. Everything else
goes through logging (console + logs/recommender.log, appended).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Settings
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # hide MLflow's start-up hint
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PART2_DIR = REPO_ROOT / "capstone_part2"
DATA_CSV = PART2_DIR / "data" / "traffic_clean_features.csv"
LOG_DIR = BASE_DIR / "logs"
MLFLOW_URI = f"sqlite:///{BASE_DIR / 'mlflow.db'}"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"

# Reuse Part 2's weather lists (one source of truth).
sys.path.insert(0, str(PART2_DIR))
from feature_engineering import (  # noqa: E402
    LOW_VISIBILITY_WEATHER, PRECIPITATION_WEATHER, SEVERE_WEATHER)

# Time-based split: train before 2017, test Jan-Jun 2017, then "production".
TEST_START = pd.Timestamp("2017-01-01")
WEATHER_TYPES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain",
                 "Smoke", "Snow", "Squall", "Thunderstorm"]

# Common feature set (time, cyclical hour/day, holiday flag, weather).
TIME_FEATURES = ["hour", "day_of_week", "is_weekend",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
HOLIDAY_FEATURES = ["is_holiday"]
WEATHER_FEATURES = ([f"weather_{w}" for w in WEATHER_TYPES]
                    + ["is_precipitation", "is_low_visibility", "is_severe_weather",
                       "temp", "clouds_all", "rain_1h", "snow_1h"])
FEATURES = TIME_FEATURES + HOLIDAY_FEATURES + WEATHER_FEATURES


def short_path(path) -> str:
    """Path relative to the repo root, so logs don't show personal folder names."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return Path(path).name


def setup_logging(log_name: str, mode: str = "w") -> None:
    """
    Console + logs/<log_name>, attached to this script's named logger only
    (never the root logger). mode="w" starts a fresh log each run; mode="a"
    keeps a history of runs.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_DIR / log_name, mode=mode, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False


def load_data() -> pd.DataFrame:
    """Load the cleaned + featured dataset made by the Part 2 pipeline."""
    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"{short_path(DATA_CSV)} not found: run `python3 pipeline.py` inside "
            "capstone_part2 first")
    df = pd.read_csv(DATA_CSV, parse_dates=["date_time"], keep_default_na=False)
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    logger.info("Loaded %s: %d rows, %d columns (%s to %s)", short_path(DATA_CSV),
                df.shape[0], df.shape[1], df["date_time"].min(), df["date_time"].max())
    return df


def weather_group(weather_main: pd.Series) -> pd.Series:
    """Group the 11 weather types into 6 easy-to-read groups."""
    groups = {"Clear": "Clear", "Clouds": "Cloudy",
              "Rain": "Rain/Drizzle", "Drizzle": "Rain/Drizzle",
              "Snow": "Snow", "Thunderstorm": "Storm", "Squall": "Storm",
              "Mist": "Low visibility", "Fog": "Low visibility",
              "Haze": "Low visibility", "Smoke": "Low visibility"}
    return weather_main.map(groups)


def day_type(df: pd.DataFrame) -> pd.Series:
    """Holiday, Weekend or Weekday for each row."""
    return np.where(df["is_holiday"] == 1, "Holiday",
                    np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))


def build_feature_rows(hour, day_of_week, is_holiday, weather_main,
                       temp, clouds_all, rain_1h=0.0, snow_1h=0.0) -> pd.DataFrame:
    """
    Turn simple inputs into model-ready rows with the same FEATURES columns used
    in training. Every argument may be a single value or a list of equal length.
    """
    rows = pd.DataFrame({"hour": hour, "day_of_week": day_of_week,
                         "is_holiday": is_holiday, "weather_main": weather_main,
                         "temp": temp, "clouds_all": clouds_all,
                         "rain_1h": rain_1h, "snow_1h": snow_1h},
                        index=range(np.size(hour)))
    unknown = set(rows["weather_main"]) - set(WEATHER_TYPES)
    if unknown:
        raise ValueError(f"Unknown weather type(s): {sorted(unknown)}; "
                         f"choose from {WEATHER_TYPES}")

    rows["is_weekend"] = (rows["day_of_week"] >= 5).astype(int)
    rows["hour_sin"] = np.sin(2 * np.pi * rows["hour"] / 24)
    rows["hour_cos"] = np.cos(2 * np.pi * rows["hour"] / 24)
    rows["dow_sin"] = np.sin(2 * np.pi * rows["day_of_week"] / 7)
    rows["dow_cos"] = np.cos(2 * np.pi * rows["day_of_week"] / 7)
    for w in WEATHER_TYPES:
        rows[f"weather_{w}"] = (rows["weather_main"] == w).astype(int)
    rows["is_precipitation"] = (rows["weather_main"].isin(PRECIPITATION_WEATHER)
                                | (rows["rain_1h"] > 0) | (rows["snow_1h"] > 0)).astype(int)
    rows["is_low_visibility"] = rows["weather_main"].isin(LOW_VISIBILITY_WEATHER).astype(int)
    rows["is_severe_weather"] = rows["weather_main"].isin(SEVERE_WEATHER).astype(int)
    return rows[FEATURES]


def load_champion(registered_name: str):
    """Load the version of a registered model that has the MLflow alias 'champion'."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(MLFLOW_URI)
    version = MlflowClient().get_model_version_by_alias(registered_name, "champion").version
    model = mlflow.sklearn.load_model(f"models:/{registered_name}@champion")
    logger.info("Loaded model %s version %s (alias 'champion') from MLflow",
                registered_name, version)
    return model, version


DAYS = {"weekday": [0, 1, 2, 3, 4], "weekend": [5, 6], "holiday": [0, 1, 2, 3, 4]}
MIN_HISTORY_ROWS = 20
WEATHER_WORDS = {"Clear": "clear weather", "Clouds": "cloudy weather", "Drizzle": "drizzle",
                 "Fog": "fog", "Haze": "haze", "Mist": "mist", "Rain": "rain",
                 "Smoke": "smoke", "Snow": "snow", "Squall": "a squall",
                 "Thunderstorm": "a thunderstorm"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommend a lower-traffic travel window "
                                                 "on westbound I-94.")
    parser.add_argument("--day-type", choices=DAYS, default="weekday")
    parser.add_argument("--weather", choices=WEATHER_TYPES, default="Clear")
    parser.add_argument("--earliest", type=int, default=7,
                        help="earliest hour you could set off (0-23, default 7)")
    parser.add_argument("--latest", type=int, default=19,
                        help="latest hour you could set off (0-23, default 19)")
    parser.add_argument("--window", type=int, default=1,
                        help="length of the travel window in hours (default 1)")
    args = parser.parse_args(argv)
    if not (0 <= args.earliest <= args.latest <= 23):
        parser.error("need 0 <= --earliest <= --latest <= 23")
    if not 1 <= args.window <= 6 or args.latest + args.window > 24:
        parser.error("--window must be 1-6 hours and end by midnight")
    return args


def typical_weather(df: pd.DataFrame, weather: str) -> dict:
    """Median temperature, cloud, rain and snow for this weather type (training data)."""
    rows = df[(df["weather_main"] == weather) & (df["date_time"] < TEST_START)]
    return {c: float(rows[c].median()) for c in ["temp", "clouds_all", "rain_1h", "snow_1h"]}


def predicted_by_hour(model, chosen_day: str, weather: str, conditions: dict) -> pd.Series:
    """Model prediction for every hour, averaged over the days of this day type."""
    hours, days = np.meshgrid(range(24), DAYS[chosen_day])
    rows = build_feature_rows(
        hour=hours.ravel(), day_of_week=days.ravel(),
        is_holiday=int(chosen_day == "holiday"), weather_main=weather, **conditions)
    pred = pd.Series(model.predict(rows), index=hours.ravel())
    return pred.groupby(level=0).mean()


def historical_by_hour(df: pd.DataFrame, chosen_day: str, weather: str) -> pd.Series:
    """Average traffic by hour for the same day type and weather group."""
    same_day = df[day_type(df) == chosen_day.title()]
    group = weather_group(pd.Series([weather])).iloc[0]
    same = same_day[weather_group(same_day["weather_main"]) == group]
    counts = same.groupby("hour").size()
    if counts.reindex(range(24), fill_value=0).min() < MIN_HISTORY_ROWS:
        logger.warning("Few historical %s rows with %s weather (minimum %d per hour); "
                       "using all %s weather for the historical average",
                       chosen_day, group, int(counts.min()) if len(counts) else 0, chosen_day)
        same = same_day
    return same.groupby("hour")["traffic_volume"].mean().reindex(range(24))


def best_and_worst_windows(pred: pd.Series, earliest: int, latest: int, window: int):
    """Average predicted volume for each possible start hour, lowest and highest."""
    starts = range(earliest, latest + 1)
    means = pd.Series({h: pred.loc[h:h + window - 1].mean() for h in starts})
    return means.idxmin(), means.min(), means.idxmax(), means.max()


def recommend(args, df, model) -> str:
    conditions = typical_weather(df, args.weather)
    pred = predicted_by_hour(model, args.day_type, args.weather, conditions)
    hist = historical_by_hour(df, args.day_type, args.weather)

    best, best_vol, worst, worst_vol = best_and_worst_windows(
        pred, args.earliest, args.latest, args.window)
    hist_best = hist.loc[best:best + args.window - 1].mean()
    hist_worst = hist.loc[worst:worst + args.window - 1].mean()
    saving = 1 - best_vol / worst_vol
    logger.info("Request: day_type=%s, weather=%s, hours %02d-%02d, window %dh -> best start "
                "%02d:00 (predicted %.0f, historical %.0f), worst start %02d:00 (predicted "
                "%.0f, historical %.0f)", args.day_type, args.weather, args.earliest,
                args.latest, args.window, best, best_vol, hist_best, worst, worst_vol,
                hist_worst)

    text = (f"For a {args.day_type} journey in {WEATHER_WORDS[args.weather]}, consider "
            f"travelling between {best:02d}:00 and {best + args.window:02d}:00, when traffic "
            f"is expected to be about {best_vol:,.0f} vehicles per hour "
            f"(historical average {hist_best:,.0f}). "
            f"Avoid {worst:02d}:00-{worst + args.window:02d}:00, the busiest window "
            f"(about {worst_vol:,.0f} vehicles per hour); the recommended window has about "
            f"{saving:.0%} less traffic.")
    if args.weather in SEVERE_WEATHER or args.weather in LOW_VISIBILITY_WEATHER:
        text += (f" {args.weather} is a risky-weather condition: busy hours in this weather "
                 "are flagged as high risk by the proxy label, so allow extra time.")
    return text


def main(argv=None) -> int:
    setup_logging("recommender.log", mode="a")
    args = parse_args(argv)
    try:
        df = load_data()
        model, _ = load_champion("traffic_volume_regressor")
        message = recommend(args, df, model)
    except Exception:
        logger.error("Could not create a recommendation", exc_info=True)
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
