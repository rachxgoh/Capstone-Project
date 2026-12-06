"""
Part 3 – Task 1: supervised machine learning.

Two models on one common feature set (time, cyclical hour/day, holiday flag, weather):
    Classification – proxy accident-risk label `high_risk`
        Logistic Regression (baseline) vs Gradient Boosting (tree-based ensemble)
    Regression – hourly `traffic_volume`
        Linear Regression (baseline) vs Gradient Boosting (tree-based ensemble)

Every model is trained on data before 2017 and tested on January–June 2017.

Run from the capstone_part3 folder:
    python supervised_models.py
"""

import logging
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Settings
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PART2_DIR = REPO_ROOT / "capstone_part2"
DATA_CSV = PART2_DIR / "data" / "traffic_clean_features.csv"
LOG_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"

# Reuse Part 2's weather lists (one source of truth).
sys.path.insert(0, str(PART2_DIR))
from feature_engineering import SEVERE_WEATHER  # noqa: E402

# Time-based split: train before 2017, test Jan-Jun 2017, then "production".
TEST_START = pd.Timestamp("2017-01-01")
PRODUCTION_START = pd.Timestamp("2017-07-01")
RANDOM_STATE = 42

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


def add_proxy_label(df: pd.DataFrame) -> pd.DataFrame:
    """Add congestion_category and high_risk exactly as given in the brief."""
    df = df.copy()

    # Congestion category (data-driven quartiles of traffic_volume)
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values

    def bucket(v):
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    part2_category = df["congestion_category"].copy()
    df["congestion_category"] = df["traffic_volume"].apply(bucket)
    n_diff = int((part2_category != df["congestion_category"]).sum())
    if n_diff:
        logger.warning("congestion_category differs from Part 2 in %d row(s); "
                       "using the brief's version", n_diff)
    else:
        logger.info("congestion_category matches Part 2 (quartiles Q1=%.1f, Q2=%.1f, Q3=%.1f)",
                    q1, q2, q3)

    # Proxy accident-risk label
    # High risk = severe/low-visibility weather conditions occurring
    # together with High/Severe congestion.
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = (
        df["weather_main"].isin(SEVERE_WEATHER)
        | (df["is_low_visibility"] == 1)
    )
    df["high_risk"] = (high_congestion & risky_weather).astype(int)

    logger.info("Added proxy label high_risk: %d of %d rows (%.1f%%) are high risk",
                int(df["high_risk"].sum()), len(df), 100 * df["high_risk"].mean())
    return df


def split_by_time(df: pd.DataFrame):
    """Return train (< 2017), test (Jan–Jun 2017) and production (Jul 2017 onward)."""
    train = df[df["date_time"] < TEST_START]
    test = df[(df["date_time"] >= TEST_START) & (df["date_time"] < PRODUCTION_START)]
    production = df[df["date_time"] >= PRODUCTION_START]
    logger.info("Time-based split: train %d rows (to %s), test %d rows (%s to %s), "
                "production %d rows (from %s)",
                len(train), train["date_time"].max().date(), len(test),
                test["date_time"].min().date(), test["date_time"].max().date(),
                len(production), production["date_time"].min().date())
    return train, test, production


def classification_models():
    """Baseline (scaler is fitted on the training data only) and tree ensemble."""
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, class_weight="balanced",
            random_state=RANDOM_STATE),
    }


def regression_models():
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.1, random_state=RANDOM_STATE),
    }


def classification_metrics(y_true, y_pred, y_prob) -> dict:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob)}


def regression_metrics(y_true, y_pred) -> dict:
    return {"mae": mean_absolute_error(y_true, y_pred), "r2": r2_score(y_true, y_pred)}


def train_and_evaluate(task, model_name, model, train, test, target):
    """Fit one model and score it on the test set."""
    X_train, y_train = train[FEATURES], train[target]
    X_test, y_test = test[FEATURES], test[target]

    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    if task == "classification":
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = classification_metrics(y_test, model.predict(X_test), y_prob)
    else:
        metrics = regression_metrics(y_test, model.predict(X_test))

    logger.info("%s / %s trained in %.1f s", task, model_name, fit_seconds)
    logger.info("%s / %s test metrics: %s", task, model_name,
                ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    return {"task": task, "model": model_name, "fit_seconds": round(fit_seconds, 2), **metrics}


def main() -> int:
    setup_logging("supervised_models.log")
    logger.info("Supervised models started")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = add_proxy_label(load_data())
    train, test, _ = split_by_time(df)
    logger.info("Common feature set: %d features: %s", len(FEATURES),
                ", ".join(FEATURES))
    logger.info("high_risk rate: train %.1f%%, test %.1f%%",
                100 * train["high_risk"].mean(), 100 * test["high_risk"].mean())

    results = []
    for name, model in classification_models().items():
        results.append(train_and_evaluate("classification", name, model, train, test,
                                          "high_risk"))
    for name, model in regression_models().items():
        results.append(train_and_evaluate("regression", name, model, train, test,
                                          "traffic_volume"))

    metrics_path = RESULTS_DIR / "supervised_metrics.csv"
    pd.DataFrame(results).round(4).to_csv(metrics_path, index=False)
    logger.info("Saved model comparison to %s", short_path(metrics_path))
    logger.info("Supervised models finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
