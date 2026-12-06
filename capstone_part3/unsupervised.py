"""
Part 3 – Task 2: unsupervised machine learning.

    K-means clustering – groups hours by time of day, weekday/weekend,
                         weather severity and traffic volume, then describes
                         what each cluster represents.

Run from the capstone_part3 folder:
    python unsupervised.py
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

logger = logging.getLogger(__name__)

# Settings
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
PART2_DIR = REPO_ROOT / "capstone_part2"
DATA_CSV = PART2_DIR / "data" / "traffic_clean_features.csv"
LOG_DIR = BASE_DIR / "logs"
FIGURES_DIR = BASE_DIR / "figures"
RESULTS_DIR = BASE_DIR / "results"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"

# Reuse Part 2's weather lists (one source of truth).
sys.path.insert(0, str(PART2_DIR))
from feature_engineering import SEVERE_WEATHER  # noqa: E402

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


CLUSTER_FEATURES = ["hour_sin", "hour_cos", "is_weekend", "weather_severity", "traffic_volume"]
K_VALUES = range(2, 9)
CHOSEN_K = 4


def add_weather_severity(df: pd.DataFrame) -> pd.DataFrame:
    """0 = clear or cloudy, 1 = rain/drizzle or low visibility, 2 = severe weather."""
    df = df.copy()
    df["weather_severity"] = np.select(
        [df["is_severe_weather"] == 1,
         (df["is_precipitation"] == 1) | (df["is_low_visibility"] == 1)],
        [2, 1], default=0)
    return df


# K-means
def choose_k(X) -> pd.DataFrame:
    """Elbow (inertia) and silhouette score for each k, plus a figure."""
    rows = []
    sample = np.random.default_rng(RANDOM_STATE).choice(len(X), 5000, replace=False)
    for k in K_VALUES:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X[sample], km.labels_[sample])
        rows.append({"k": k, "inertia": round(km.inertia_, 1), "silhouette": round(sil, 4)})
        logger.info("k=%d: inertia=%.1f, silhouette=%.4f", k, km.inertia_, sil)
    scores = pd.DataFrame(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(scores["k"], scores["inertia"], marker="o")
    ax1.set(title="Elbow method", xlabel="Number of clusters (k)", ylabel="Inertia")
    ax2.plot(scores["k"], scores["silhouette"], marker="o", color="tab:orange")
    ax2.set(title="Silhouette score (5,000-row sample)", xlabel="Number of clusters (k)",
            ylabel="Silhouette")
    for ax in (ax1, ax2):
        ax.axvline(CHOSEN_K, color="grey", linestyle="--", linewidth=1)
    fig.tight_layout()
    path = FIGURES_DIR / "kmeans_choose_k.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info("Saved figure %s", short_path(path))
    return scores


def describe_cluster(profile: pd.Series) -> str:
    """Plain-language name for a cluster from its averages."""
    volume = profile["mean_volume"]
    level = ("very low" if volume < 1500 else "moderate" if volume < 3500
             else "high" if volume < 5000 else "very high")
    day = "weekend" if profile["weekend_share"] > 0.5 else "weekday"
    hours = ("daytime (06-19)" if profile["share_06_to_19"] > 0.9
             else "night-time" if profile["share_06_to_19"] < 0.1 else "all hours")
    bad = profile["severe_or_bad_weather_share"]
    weather = ("rain, snow, storms or low visibility" if bad > 0.9
               else "clear or cloudy weather" if bad < 0.1 else "mixed weather")
    return f"{level} traffic: {day}, {hours}, {weather}"


def run_kmeans(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    scores = choose_k(X)
    scores.to_csv(RESULTS_DIR / "kmeans_k_scores.csv", index=False)

    km = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=RANDOM_STATE).fit(X)
    df = df.assign(cluster=km.labels_)
    logger.info("K-means fitted with k=%d on %d rows using %s", CHOSEN_K, len(df),
                ", ".join(CLUSTER_FEATURES))

    profiles = df.groupby("cluster").agg(
        rows=("traffic_volume", "size"),
        mean_volume=("traffic_volume", "mean"),
        share_06_to_19=("hour", lambda h: h.between(6, 19).mean()),
        weekend_share=("is_weekend", "mean"),
        mean_weather_severity=("weather_severity", "mean"),
        severe_or_bad_weather_share=("weather_severity", lambda s: (s > 0).mean()),
        high_risk_share=("high_risk", "mean"),
    ).round(3)
    profiles["description"] = profiles.apply(describe_cluster, axis=1)
    path = RESULTS_DIR / "kmeans_cluster_profiles.csv"
    profiles.to_csv(path)
    for cluster, p in profiles.iterrows():
        logger.info("Cluster %d (%d rows, mean volume %.0f): %s", cluster, p["rows"],
                    p["mean_volume"], p["description"])
    logger.info("Saved cluster profiles to %s", short_path(path))
    return profiles


def main() -> int:
    setup_logging("unsupervised.log")
    logger.info("Unsupervised learning started")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = add_weather_severity(add_proxy_label(load_data()))
    run_kmeans(df)
    logger.info("Unsupervised learning finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
