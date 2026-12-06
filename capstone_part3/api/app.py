"""
Part 3 – Task 6.3: deployment mock-up with FastAPI.

Serves the champion traffic-volume regression model from the MLflow model
registry. Send the hour, day, holiday flag and weather; get back the predicted
traffic volume and its congestion level.

Start the server (from the capstone_part3 folder):
    python api/app.py

Then, in a second terminal:
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
         -d '{"hour": 8, "day_of_week": 2, "is_holiday": false, "weather_main": "Rain", "temp_c": 12}'

Interactive docs: http://127.0.0.1:8000/docs
Log file: logs/api.log
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Settings
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # hide MLflow's start-up hint
BASE_DIR = Path(__file__).resolve().parent.parent   # capstone_part3/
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


MODEL_NAME = "traffic_volume_regressor"
STATE = {}


class TrafficInput(BaseModel):
    hour: int = Field(ge=0, le=23, description="Hour of the day, 0-23")
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday ... 6 = Sunday")
    is_holiday: bool = False
    weather_main: str = Field(description=f"One of {WEATHER_TYPES}")
    temp_c: float = Field(ge=-45, le=45, description="Temperature in °C")
    clouds_all: float = Field(default=40, ge=0, le=100, description="Cloud cover %")
    rain_1h: float = Field(default=0, ge=0, description="Rain in the last hour, mm")
    snow_1h: float = Field(default=0, ge=0, description="Snow in the last hour, mm")


class TrafficPrediction(BaseModel):
    predicted_traffic_volume: int
    congestion_level: str
    model_name: str
    model_version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and the congestion thresholds once, at start-up."""
    STATE["model"], STATE["version"] = load_champion(MODEL_NAME)
    df = load_data()
    STATE["quartiles"] = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).to_list()
    logger.info("API ready: serving %s version %s", MODEL_NAME, STATE["version"])
    yield
    logger.info("API shutting down")


app = FastAPI(title="I-94 traffic volume API (Part 3 mock-up)", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def log_bad_input(request: Request, exc: RequestValidationError):
    logger.warning("Rejected invalid request to %s: %s", request.url.path,
                   "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/health")
def health():
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": str(STATE["version"])}


@app.post("/predict", response_model=TrafficPrediction)
def predict(item: TrafficInput):
    if item.weather_main not in WEATHER_TYPES:
        logger.warning("Rejected unknown weather type '%s'", item.weather_main)
        return JSONResponse(status_code=422, content={
            "detail": f"weather_main must be one of {WEATHER_TYPES}"})

    rows = build_feature_rows(
        hour=item.hour, day_of_week=item.day_of_week, is_holiday=int(item.is_holiday),
        weather_main=item.weather_main, temp=item.temp_c + 273.15,
        clouds_all=item.clouds_all, rain_1h=item.rain_1h, snow_1h=item.snow_1h)
    volume = max(0.0, float(STATE["model"].predict(rows)[0]))

    q1, q2, q3 = STATE["quartiles"]
    level = ("Low" if volume <= q1 else "Medium" if volume <= q2
             else "High" if volume <= q3 else "Severe")
    logger.info("Prediction: hour=%d, day_of_week=%d, holiday=%s, weather=%s, temp_c=%.1f "
                "-> %.0f vehicles/hour (%s)", item.hour, item.day_of_week, item.is_holiday,
                item.weather_main, item.temp_c, volume, level)
    return TrafficPrediction(predicted_traffic_volume=round(volume), congestion_level=level,
                             model_name=MODEL_NAME, model_version=str(STATE["version"]))


if __name__ == "__main__":
    setup_logging("api.log", mode="a")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
