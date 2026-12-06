"""
Part 3 – Tasks 6.4 and 6.5: monitoring simulation and PASS / ALERT alerting.

The champion regression model was trained on data before 2017 and tested on
January–June 2017. Here we pretend it was deployed on 1 July 2017 and check each
month of "production" data (July 2017 – September 2018) for:

    Prediction error drift – the month's MAE compared with the test MAE.
                             ALERT if it is more than MAE_ALERT_RATIO times higher.
    Feature distribution drift – Population Stability Index (PSI) of temperature
                             and weather type, compared with the SAME calendar
                             month in the training data (so normal seasonal
                             change is not flagged). ALERT if PSI > PSI_ALERT.
                             Cloud cover PSI is reported for information only:
                             clouds_all is stored as a few fixed codes whose use
                             changes between years, so its PSI mostly measures a
                             change in how it is recorded, not in the weather.

Each month gets PASS / Normal or ALERT / Requires investigation. The results are
printed as a table (the dashboard), saved to results/monitoring_report.csv,
drawn in figures/monitoring_dashboard.png and logged to MLflow.

Run from the capstone_part3 folder:
    python monitoring.py
"""

import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error  # noqa: E402

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # hide MLflow's start-up hint
import mlflow  # noqa: E402

logger = logging.getLogger(__name__)

# Settings
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PART2_DIR = REPO_ROOT / "capstone_part2"
DATA_CSV = PART2_DIR / "data" / "traffic_clean_features.csv"
LOG_DIR = BASE_DIR / "logs"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"
MLFLOW_URI = f"sqlite:///{BASE_DIR / 'mlflow.db'}"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"

# Time-based split: train before 2017, test Jan-Jun 2017, then "production".
TEST_START = pd.Timestamp("2017-01-01")
PRODUCTION_START = pd.Timestamp("2017-07-01")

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
MAE_ALERT_RATIO = 1.25        # month MAE more than 25% above the test MAE
PSI_ALERT = 0.25              # common rule of thumb: < 0.1 stable, 0.1-0.25 moderate, > 0.25 major
NUMERIC_DRIFT_FEATURES = ["temp"]
CATEGORICAL_DRIFT_FEATURES = ["weather_main"]
INFO_ONLY_FEATURES = ["clouds_all"]   # reported, not used for alerts
EPS = 1e-4


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI with bins cut at the reference deciles."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference) + EPS
    cur = np.histogram(current, edges)[0] / len(current) + EPS
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference) | set(current))
    ref = reference.value_counts(normalize=True).reindex(cats, fill_value=0) + EPS
    cur = current.value_counts(normalize=True).reindex(cats, fill_value=0) + EPS
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check_month(month, batch, train, model, baseline_mae) -> dict:
    mae = mean_absolute_error(batch["traffic_volume"], model.predict(batch[FEATURES]))
    reference = train[train["date_time"].dt.month == month.month]
    row = {"month": str(month), "rows": len(batch), "mae": round(mae, 1),
           "mae_ratio": round(mae / baseline_mae, 2)}
    for col in NUMERIC_DRIFT_FEATURES + INFO_ONLY_FEATURES:
        row[f"psi_{col}"] = round(psi_numeric(reference[col], batch[col]), 3)
    for col in CATEGORICAL_DRIFT_FEATURES:
        row[f"psi_{col}"] = round(psi_categorical(reference[col], batch[col]), 3)

    reasons = []
    if row["mae_ratio"] > MAE_ALERT_RATIO:
        reasons.append(f"error drift: MAE {mae:.0f} is {row['mae_ratio']:.2f}x the test MAE")
    for col in NUMERIC_DRIFT_FEATURES + CATEGORICAL_DRIFT_FEATURES:
        if row[f"psi_{col}"] > PSI_ALERT:
            reasons.append(f"feature drift: PSI({col}) = {row[f'psi_{col}']:.2f}")
    row["status"] = "ALERT / Requires investigation" if reasons else "PASS / Normal"
    row["reasons"] = "; ".join(reasons)

    if reasons:
        logger.warning("%s ALERT: %s", month, row["reasons"])
    else:
        logger.info("%s PASS: MAE %.0f (%.2fx test MAE), PSI(temp) and PSI(weather_main) "
                    "<= %.2f", month, mae, row["mae_ratio"], PSI_ALERT)
    for col in INFO_ONLY_FEATURES:
        logger.info("%s info only: PSI(%s) = %.2f", month, col, row[f"psi_{col}"])
    return row


def plot_dashboard(report: pd.DataFrame, baseline_mae: float) -> None:
    alert = report["status"].str.startswith("ALERT")
    colours = np.where(alert, "tab:red", "tab:green")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.bar(report["month"], report["mae"], color=colours)
    ax1.axhline(baseline_mae, color="black", linewidth=1, label=f"Test MAE ({baseline_mae:.0f})")
    ax1.axhline(baseline_mae * MAE_ALERT_RATIO, color="tab:red", linestyle="--", linewidth=1,
                label=f"Alert threshold ({MAE_ALERT_RATIO}x)")
    ax1.set(title="Monitoring dashboard: monthly prediction error (green = PASS, red = ALERT)",
            ylabel="MAE (vehicles/hour)")
    ax1.legend(loc="upper left")

    psi_cols = [c for c in report.columns if c.startswith("psi_")]
    width = 0.8 / len(psi_cols)
    x = np.arange(len(report))
    for i, col in enumerate(psi_cols):
        label = col.replace("psi_", "")
        if label in INFO_ONLY_FEATURES:
            label += " (info only)"
        ax2.bar(x + i * width - 0.4 + width / 2, report[col], width, label=label)
    ax2.axhline(PSI_ALERT, color="tab:red", linestyle="--", linewidth=1,
                label=f"Alert threshold ({PSI_ALERT})")
    ax2.set(title="Feature drift vs the same month in training (PSI)", ylabel="PSI")
    ax2.set_xticks(x, report["month"], rotation=45, ha="right")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = FIGURES_DIR / "monitoring_dashboard.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved figure %s", short_path(path))


def main() -> int:
    setup_logging("monitoring.log")
    logger.info("Monitoring simulation started")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        df = load_data()
        model, version = load_champion(MODEL_NAME)
    except Exception:
        logger.error("Monitoring stopped: could not load the data or the model", exc_info=True)
        return 1

    train, test, production = split_by_time(df)
    baseline_mae = mean_absolute_error(test["traffic_volume"], model.predict(test[FEATURES]))
    logger.info("Baseline: test MAE = %.1f; alert if a month's MAE > %.1f or PSI(temp) or "
                "PSI(weather_main) > %.2f",
                baseline_mae, baseline_mae * MAE_ALERT_RATIO, PSI_ALERT)

    months = production["date_time"].dt.to_period("M")
    report = pd.DataFrame([check_month(m, batch, train, model, baseline_mae)
                           for m, batch in production.groupby(months)])

    path = RESULTS_DIR / "monitoring_report.csv"
    report.to_csv(path, index=False)
    logger.info("Saved monitoring report to %s", short_path(path))
    plot_dashboard(report, baseline_mae)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("part3_monitoring")
    with mlflow.start_run(run_name=f"{MODEL_NAME}_v{version}_monitoring"):
        mlflow.log_params({"model": MODEL_NAME, "model_version": version,
                           "mae_alert_ratio": MAE_ALERT_RATIO, "psi_alert": PSI_ALERT})
        mlflow.log_metric("baseline_test_mae", baseline_mae)
        for step, row in report.iterrows():
            mlflow.log_metrics({k: row[k] for k in report.columns
                                if k == "mae" or k.startswith("psi_")}, step=step)
        mlflow.log_metric("months_alert", int(report["status"].str.startswith("ALERT").sum()))
        mlflow.log_artifact(str(path))

    n_alert = int(report["status"].str.startswith("ALERT").sum())
    overall = "ALERT / Requires investigation" if n_alert else "PASS / Normal"
    logger.info("Monitoring finished: %d of %d months ALERT; overall status %s",
                n_alert, len(report), overall)

    # The dashboard for the person running the check.
    print(f"\nModel monitoring: {MODEL_NAME} v{version} (test MAE {baseline_mae:.0f})")
    print(report[["month", "rows", "mae", "mae_ratio"]
                 + [c for c in report.columns if c.startswith("psi_")]
                 + ["status"]].to_string(index=False))
    print(f"\nOVERALL STATUS: {overall} ({n_alert} of {len(report)} months flagged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
