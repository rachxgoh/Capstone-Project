"""
Part 3 – Task 3: deep learning (LSTM) with explainability (SHAP).

LSTM: uses the previous 24 hours (traffic volume, time encodings, holiday flag
and weather) to predict the next hour's traffic volume.

An LSTM is hard to explain directly, so SHAP is applied to a comparable
tree-based model (gradient boosting) trained on the same problem: the same
target hours and the same past information, given as lag features.

Both models are trained on hours before 2017 and tested on January–June 2017
(the same split as Task 1), and both runs are tracked in MLflow.

Run from the capstone_part3 folder:
    python deep_learning.py
"""

import logging
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from torch import nn  # noqa: E402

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
RANDOM_STATE = 42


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


WINDOW = 24                 # hours of history per prediction
STEP_FEATURES = ["volume_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "is_holiday", "temp_scaled", "is_precipitation", "is_low_visibility",
                 "is_severe_weather"]
HIDDEN_SIZE = 64
EPOCHS = 15
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
SHAP_SAMPLE = 2000
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


class TrafficLSTM(nn.Module):
    """One LSTM layer followed by a linear layer that outputs the next-hour volume."""

    def __init__(self, n_features: int, hidden_size: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h_last, _) = self.lstm(x)
        return self.out(h_last[-1]).squeeze(-1)


def hourly_series(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hour (the source repeats an hour when it has several weather types)."""
    hourly = df.drop_duplicates("date_time", keep="first").reset_index(drop=True)
    logger.warning("Dropped %d repeated-timestamp row(s) to get one row per hour for the "
                   "sequence model (reason: same hour listed once per weather condition)",
                   len(df) - len(hourly))

    # Scale volume and temperature with training-period statistics only.
    train_mask = hourly["date_time"] < TEST_START
    v_mean, v_std = hourly.loc[train_mask, "traffic_volume"].agg(["mean", "std"])
    t_mean, t_std = hourly.loc[train_mask, "temp"].agg(["mean", "std"])
    hourly["volume_scaled"] = (hourly["traffic_volume"] - v_mean) / v_std
    hourly["temp_scaled"] = (hourly["temp"] - t_mean) / t_std
    hourly.attrs.update(v_mean=v_mean, v_std=v_std)
    return hourly


def make_windows(hourly: pd.DataFrame):
    """
    Build (24-hour history, next hour) pairs. A pair is kept only when the 25
    hours are consecutive, so no window crosses a gap in the data.
    """
    times = hourly["date_time"].to_numpy()
    values = hourly[STEP_FEATURES].to_numpy(dtype=np.float32)
    targets = np.arange(WINDOW, len(hourly))
    continuous = (times[targets] - times[targets - WINDOW]) == np.timedelta64(WINDOW, "h")
    targets = targets[continuous]
    logger.info("Built %d windows of %d consecutive hours (%d skipped because of gaps)",
                len(targets), WINDOW, int((~continuous).sum()))

    X = np.stack([values[t - WINDOW:t] for t in targets])
    target_times = pd.Series(times[targets])
    train = (target_times < TEST_START).to_numpy()
    test = ((target_times >= TEST_START)
            & (target_times < PRODUCTION_START)).to_numpy()
    return X, targets, train, test


def train_lstm(X_train, y_train):
    torch.manual_seed(RANDOM_STATE)
    # Last 10% of the training windows (in time order) are used to watch for overfitting.
    n_val = len(X_train) // 10
    X_fit, y_fit = torch.tensor(X_train[:-n_val]), torch.tensor(y_train[:-n_val])
    X_val, y_val = torch.tensor(X_train[-n_val:]), torch.tensor(y_train[-n_val:])

    model = TrafficLSTM(X_train.shape[2], HIDDEN_SIZE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(RANDOM_STATE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(X_fit), generator=generator)
        total = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            optimiser.zero_grad()
            loss = loss_fn(model(X_fit[batch]), y_fit[batch])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        train_loss = total / len(X_fit)
        mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch)
        logger.info("Epoch %2d/%d: train loss %.4f, validation loss %.4f",
                    epoch, EPOCHS, train_loss, val_loss)
    return model


def run_lstm(hourly, X, targets, train, test) -> dict:
    v_mean, v_std = hourly.attrs["v_mean"], hourly.attrs["v_std"]
    y = hourly["volume_scaled"].to_numpy(dtype=np.float32)[targets]

    with mlflow.start_run(run_name="lstm") as run:
        mlflow.log_params({"window_hours": WINDOW, "hidden_size": HIDDEN_SIZE,
                           "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                           "learning_rate": LEARNING_RATE, "n_step_features": len(STEP_FEATURES),
                           "train_windows": int(train.sum()), "test_windows": int(test.sum())})
        start = time.perf_counter()
        model = train_lstm(X[train], y[train])
        fit_seconds = time.perf_counter() - start

        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(X[test])).numpy() * v_std + v_mean
        actual = hourly["traffic_volume"].to_numpy()[targets][test]
        metrics = {"mae": mean_absolute_error(actual, pred), "r2": r2_score(actual, pred)}
        mlflow.log_metrics({**metrics, "fit_seconds": fit_seconds})
        mlflow.pytorch.log_model(model, name="model", registered_model_name="traffic_lstm",
                                 input_example=X[test][:2])

    logger.info("LSTM trained in %.1f s (run %s); test MAE=%.1f, R2=%.4f",
                fit_seconds, run.info.run_id, metrics["mae"], metrics["r2"])
    plot_test_week(hourly["date_time"].to_numpy()[targets][test], actual, pred)
    return {"model": "lstm", "fit_seconds": round(fit_seconds, 1), **metrics}


def plot_test_week(times, actual, pred):
    """First full week (Monday to Sunday) of the test period: actual vs predicted."""
    times = pd.to_datetime(times)
    start = times[times.dayofweek == 0][0].normalize()
    week = (times >= start) & (times < start + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(times[week], actual[week], label="Actual", linewidth=1.5)
    ax.plot(times[week], pred[week], label="LSTM prediction", linewidth=1.2, linestyle="--")
    ax.set(title=f"LSTM next-hour predictions, week starting {start.date()}",
           xlabel="Date", ylabel="Vehicles per hour")
    ax.legend()
    fig.tight_layout()
    path = FIGURES_DIR / "lstm_test_week.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved figure %s", short_path(path))


def lag_features(hourly, targets) -> pd.DataFrame:
    """The same past information as the LSTM, written as columns for a tree model."""
    last = targets - 1                      # the most recent hour the LSTM sees
    volume = hourly["traffic_volume"].to_numpy()
    frame = pd.DataFrame({
        "volume_1h_ago": volume[targets - 1],
        "volume_2h_ago": volume[targets - 2],
        "volume_3h_ago": volume[targets - 3],
        "volume_24h_ago": volume[targets - 24],
        "mean_volume_last_24h": np.array([volume[t - WINDOW:t].mean() for t in targets]),
    })
    for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "temp",
                "is_precipitation", "is_low_visibility", "is_severe_weather"]:
        frame[f"{col}_last_hour"] = hourly[col].to_numpy()[last]
    return frame


def run_tree_with_shap(hourly, targets, train, test) -> dict:
    X = lag_features(hourly, targets)
    y = hourly["traffic_volume"].to_numpy()[targets]

    with mlflow.start_run(run_name="gradient_boosting_for_shap") as run:
        model = HistGradientBoostingRegressor(max_iter=200, random_state=RANDOM_STATE)
        start = time.perf_counter()
        model.fit(X[train], y[train])
        fit_seconds = time.perf_counter() - start
        pred = model.predict(X[test])
        metrics = {"mae": mean_absolute_error(y[test], pred), "r2": r2_score(y[test], pred)}
        mlflow.log_params({"algorithm": "gradient_boosting", "n_features": X.shape[1],
                           "train_windows": int(train.sum()), "test_windows": int(test.sum())})
        mlflow.log_metrics({**metrics, "fit_seconds": fit_seconds})
        mlflow.sklearn.log_model(model, name="model", input_example=X.head(3).astype(float),
                                 skops_trusted_types=TRUSTED_TYPES)

        # SHAP on a random sample of test windows.
        sample = X[test].sample(SHAP_SAMPLE, random_state=RANDOM_STATE)
        shap_values = shap.TreeExplainer(model).shap_values(sample)
        importance = (pd.DataFrame({"feature": X.columns,
                                    "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
                      .sort_values("mean_abs_shap", ascending=False).round(1))
        path = RESULTS_DIR / "shap_importance.csv"
        importance.to_csv(path, index=False)

        shap.summary_plot(shap_values, sample, show=False, max_display=14)
        fig = plt.gcf()
        fig.suptitle("SHAP values: what drives the next-hour traffic prediction")
        fig.tight_layout()
        fig_path = FIGURES_DIR / "shap_summary.png"
        fig.savefig(fig_path, dpi=120)
        plt.close(fig)
        mlflow.log_artifact(str(fig_path))
        mlflow.log_artifact(str(path))

    logger.info("Gradient boosting (lag features) trained in %.1f s (run %s); test MAE=%.1f, "
                "R2=%.4f", fit_seconds, run.info.run_id, metrics["mae"], metrics["r2"])
    for _, r in importance.head(5).iterrows():
        logger.info("SHAP: %s has mean |SHAP| = %.1f vehicles", r["feature"], r["mean_abs_shap"])
    logger.info("Saved SHAP importance to %s and figure %s", short_path(path),
                short_path(fig_path))
    return {"model": "gradient_boosting_lag_features", "fit_seconds": round(fit_seconds, 1),
            **metrics}


def main() -> int:
    setup_logging("deep_learning.log")
    logger.info("Deep learning started")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("part3_deep_learning_next_hour_volume")

    hourly = hourly_series(load_data())
    X, targets, train, test = make_windows(hourly)
    logger.info("Windows: %d train (target before %s), %d test (to %s)", int(train.sum()),
                TEST_START.date(), int(test.sum()), PRODUCTION_START.date())

    results = [run_lstm(hourly, X, targets, train, test),
               run_tree_with_shap(hourly, targets, train, test)]
    path = RESULTS_DIR / "deep_learning_metrics.csv"
    pd.DataFrame(results).round(4).to_csv(path, index=False)
    logger.info("Saved LSTM vs tree model comparison to %s", short_path(path))
    logger.info("Deep learning finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
