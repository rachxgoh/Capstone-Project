"""
Part 2 – Task 1: reproducible traffic data pipeline.

How to run:

    1. load the raw CSV
    2. validate the schema (expected columns)
    3. clean the data (one step and one log message per cleaning rule)
    4. feature engineering       -> feature_engineering.py
    5. save the cleaned + featured dataset for Part 3
    6. create and save the figures -> visualizations.py

Run from anywhere:
    python pipeline.py            # normal run (INFO and above)
    python pipeline.py --debug    # also shows DEBUG intermediate values

Logging is configured ONLY in this file (the entry point). Other modules just
call logging.getLogger(__name__).
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_engineering
import visualizations

logger = logging.getLogger(__name__)

# Settings
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
RAW_CSV = BASE_DIR.parent / "part1_data_analytics" / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT_CSV = BASE_DIR / "data" / "traffic_clean_features.csv"
FIGURES_DIR = BASE_DIR / "figures"
LOG_FILE = BASE_DIR / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]
TEXT_COLUMNS = ["holiday", "weather_main", "weather_description"]
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Physically plausible limits used to spot impossible sensor readings.
TEMP_MIN_K = 200.0      # about -73 °C: far colder than any Minneapolis record
TEMP_MAX_K = 330.0      # about +57 °C: hotter than any Minneapolis record
RAIN_MAX_MM = 1000.0    # one hour of rain above 1,000 mm is not physically plausible
CLOUDS_RANGE = (0, 100)  # clouds_all is a percentage

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"


def short_path(path: Path) -> str:
    """Path relative to the repo root, so logs don't show personal folder names."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return Path(path).name


class PipelineError(Exception):
    """Raised when the pipeline cannot continue."""


# Logging set-up (entry point only)
def setup_logging(debug: bool = False) -> None:
    """Send log messages to both the console and pipeline.log."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # mode="w" starts a fresh log for every run, so pipeline.log is a clean sample.
    file_handler = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    for name in (__name__, feature_engineering.__name__, visualizations.__name__):
        module_logger = logging.getLogger(name)
        module_logger.setLevel(level)
        module_logger.handlers.clear()
        module_logger.addHandler(console_handler)
        module_logger.addHandler(file_handler)
        module_logger.propagate = False


# Stage 1: load
def load_raw_data(path: Path) -> pd.DataFrame:
    """Read the raw CSV, turning file and parsing problems into PipelineError."""
    logger.info("Loading raw data from %s", short_path(path))
    try:
        with open(path, "r", encoding="utf-8") as f:
            # keep_default_na=False: the text "None" in `holiday` means
            # "not a holiday", so pandas must not turn it into a missing value.
            df = pd.read_csv(f, keep_default_na=False)
    except FileNotFoundError as err:
        raise PipelineError(f"Raw data file not found: {short_path(path)}") from err
    except PermissionError as err:
        raise PipelineError(f"No permission to read: {short_path(path)}") from err
    except UnicodeDecodeError as err:
        raise PipelineError(f"File is not valid UTF-8 text: {short_path(path)}") from err
    except pd.errors.EmptyDataError as err:
        raise PipelineError(f"Raw data file is empty: {short_path(path)}") from err
    except pd.errors.ParserError as err:
        raise PipelineError(f"Could not parse CSV file: {short_path(path)}") from err

    logger.info("Raw data loaded successfully: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


# Stage 2: validate schema
def validate_schema(df: pd.DataFrame) -> None:
    """Check every expected column is present before any processing."""
    missing = []
    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            missing.append(column)

    if missing:
        raise PipelineError(f"Schema check failed – missing columns: {missing}")

    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema check: %d unexpected extra column(s) will be ignored: %s",
                       len(extra), extra)
    if df.empty:
        raise PipelineError("Schema check failed – the file has no data rows")

    logger.info("Schema check passed: all %d expected columns present", len(EXPECTED_COLUMNS))


# Stage 3: cleaning steps (each logs its own message)
def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Trim spaces and make text labels consistent."""
    df = df.copy()

    # 3a. Trim leading/trailing spaces in every text column.
    for column in TEXT_COLUMNS:
        stripped = df[column].astype(str).str.strip()
        changed = int((stripped != df[column]).sum())
        df[column] = stripped
        if changed:
            logger.warning("Trimmed spaces in %d row(s) of '%s' (reason: inconsistent text)",
                           changed, column)
        else:
            logger.info("Checked '%s' for extra spaces: none found", column)

    # 3b. weather_description: same label written in different cases
    #     (e.g. "Sky is Clear" vs "sky is clear") -> lower case.
    lowered = df["weather_description"].str.lower()
    changed = int((lowered != df["weather_description"]).sum())
    df["weather_description"] = lowered
    if changed:
        logger.warning("Standardised %d row(s) of 'weather_description' to lower case "
                       "(reason: same label written in different cases, e.g. 'Sky is Clear')",
                       changed)

    # 3c. weather_main: use Title Case consistently.
    titled = df["weather_main"].str.title()
    changed = int((titled != df["weather_main"]).sum())
    df["weather_main"] = titled
    if changed:
        logger.warning("Standardised %d row(s) of 'weather_main' to Title Case", changed)
    else:
        logger.info("Checked 'weather_main' labels: already consistent (%d categories)",
                    df["weather_main"].nunique())

    # 3d. holiday: the text "None" means "not a holiday". Replace it with an
    #     explicit label so no tool later mistakes it for a missing value.
    is_none = df["holiday"].isin(["None", ""])
    df.loc[is_none, "holiday"] = "No Holiday"
    logger.warning("Relabelled %d row(s) of 'holiday' from 'None' to 'No Holiday' "
                   "(reason: 'None' is a label, not a missing value)", int(is_none.sum()))
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Turn date_time text into real datetimes and drop rows that fail."""
    df = df.copy()
    parsed = pd.to_datetime(df["date_time"], format=DATE_FORMAT, errors="coerce")
    bad = int(parsed.isna().sum())
    df["date_time"] = parsed
    if bad:
        df = df[df["date_time"].notna()]
        logger.warning("Dropped %d row(s) with an invalid 'date_time' (reason: could not be "
                       "parsed as %s)", bad, DATE_FORMAT)
    else:
        logger.info("Parsed 'date_time': all %d values valid (%s to %s)",
                    len(df), df["date_time"].min(), df["date_time"].max())
    return df


def check_numeric_and_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Make sure numeric columns are numbers and report/handle missing values."""
    df = df.copy()
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    missing_counts = df[EXPECTED_COLUMNS].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if missing_counts.empty:
        logger.info("Checked for missing values: none found in any column")
        return df

    # traffic_volume is the target, so rows without it cannot be used.
    if "traffic_volume" in missing_counts:
        n = int(missing_counts["traffic_volume"])
        df = df[df["traffic_volume"].notna()]
        logger.warning("Dropped %d row(s) with missing 'traffic_volume' (reason: target missing)", n)
    for column, n in missing_counts.items():
        if column != "traffic_volume":
            logger.warning("Found %d missing value(s) in '%s'; they will be imputed with the "
                           "monthly median", int(n), column)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows; keep rows that only share a timestamp."""
    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    if n_dupes:
        logger.warning("Dropped %d exact duplicate row(s) (reason: identical in every column)",
                       n_dupes)
    else:
        logger.info("Checked for exact duplicate rows: none found")

    repeated = int(df["date_time"].duplicated().sum())
    logger.info("Kept %d row(s) that repeat an earlier timestamp: the source records one row "
                "per weather condition in the same hour, so these are not errors", repeated)
    return df


def impute_by_month(df: pd.DataFrame, column: str, bad_mask: pd.Series, reason: str) -> pd.DataFrame:
    """
    Replace flagged values with the median of the SAME month (year + month),
    worked out from the valid readings in that month only.
    """
    df = df.copy()
    n_bad = int(bad_mask.sum())
    if n_bad == 0:
        logger.info("Checked '%s' for %s: none found", column, reason)
        return df

    df.loc[bad_mask, column] = np.nan
    month_key = df["date_time"].dt.to_period("M")

    # Loop month by month so each bad value gets its own month's median,
    # not one global average for the whole dataset.
    for month in sorted(month_key[bad_mask].unique()):
        in_month = month_key == month
        valid_values = df.loc[in_month & ~bad_mask, column]
        if valid_values.empty:
            fill_value = df.loc[~bad_mask, column].median()
            logger.warning("No valid '%s' readings in %s; using the overall median %.2f instead",
                           column, month, fill_value)
        else:
            fill_value = valid_values.median()
        to_fill = in_month & bad_mask
        df.loc[to_fill, column] = fill_value
        logger.debug("Month %s: median '%s' = %.2f applied to %d row(s)",
                     month, column, fill_value, int(to_fill.sum()))

    logger.warning("Imputed %d row(s) of '%s' with the monthly median (reason: %s)",
                   n_bad, column, reason)
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Find impossible sensor readings and fix them (one log message per rule)."""
    bad_temp = (df["temp"] < TEMP_MIN_K) | (df["temp"] > TEMP_MAX_K) | df["temp"].isna()
    df = impute_by_month(df, "temp", bad_temp,
                         f"impossible temperature outside {TEMP_MIN_K:.0f}–{TEMP_MAX_K:.0f} K, "
                         "e.g. 0 K sensor errors")

    # Rainfall: one reading of 9,831 mm in a single hour is impossible.
    bad_rain = (df["rain_1h"] > RAIN_MAX_MM) | (df["rain_1h"] < 0) | df["rain_1h"].isna()
    df = impute_by_month(df, "rain_1h", bad_rain,
                         f"impossible rainfall above {RAIN_MAX_MM:,.0f} mm in one hour or below 0")

    bad_snow = (df["snow_1h"] < 0) | df["snow_1h"].isna()
    df = impute_by_month(df, "snow_1h", bad_snow, "negative or missing snowfall")

    low, high = CLOUDS_RANGE
    bad_clouds = (df["clouds_all"] < low) | (df["clouds_all"] > high) | df["clouds_all"].isna()
    df = impute_by_month(df, "clouds_all", bad_clouds, f"cloud cover outside {low}–{high}%")

    # Traffic volume cannot be negative; we drop rather than invent the target.
    bad_traffic = df["traffic_volume"] < 0
    if bad_traffic.any():
        df = df[~bad_traffic]
        logger.warning("Dropped %d row(s) with negative 'traffic_volume' (reason: impossible value)",
                       int(bad_traffic.sum()))
    else:
        logger.info("Checked 'traffic_volume' for negative values: none found")
    return df.reset_index(drop=True)


def report_known_anomalies(df: pd.DataFrame) -> None:
    """Log data gaps and near-zero traffic days. These rows are kept, not changed."""
    hours = df["date_time"].drop_duplicates().sort_values()
    gaps = hours.diff()
    long_gaps = gaps[gaps > pd.Timedelta(days=7)]
    for idx, gap in long_gaps.items():
        end = hours.loc[idx]
        logger.warning("Data gap of %s ending %s (reason: sensor offline; rows kept, no data "
                       "to fill)", gap, end)

    daily = df.groupby(df["date_time"].dt.date)["traffic_volume"].mean()
    low_days = daily[daily < 500]
    if not low_days.empty:
        logger.warning("%d day(s) with average traffic below 500 vehicles/hour: %s "
                       "(possible road closure, sensor fault or only part of the day "
                       "recorded; rows kept)",
                       len(low_days), ", ".join(str(d) for d in low_days.index))


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run every cleaning step in order."""
    rows_before = len(df)
    df = standardise_categoricals(df)
    df = parse_dates(df)
    df = check_numeric_and_missing(df)
    df = remove_duplicates(df)
    df = handle_outliers(df)
    report_known_anomalies(df)
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    logger.info("Cleaning finished: %d rows in, %d rows out (%d removed)",
                rows_before, len(df), rows_before - len(df))
    return df


# Stage 5: save
def save_dataset(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except OSError as err:
        raise PipelineError(f"Could not write output file: {short_path(path)}") from err
    logger.info("Saved cleaned and featured dataset to %s (%d rows, %d columns)",
                short_path(path), df.shape[0], df.shape[1])


# Main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Part 2 traffic data pipeline.")
    parser.add_argument("--input", type=Path, default=RAW_CSV, help="path to the raw CSV")
    parser.add_argument("--debug", action="store_true",
                        help="show DEBUG messages (intermediate values)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(debug=args.debug)
    logger.info("Pipeline started (log level: %s)", "DEBUG" if args.debug else "INFO")

    try:
        raw = load_raw_data(args.input)
        validate_schema(raw)
        clean = clean_data(raw)
        featured = feature_engineering.build_features(clean)
        save_dataset(featured, OUTPUT_CSV)
        visualizations.create_all_figures(featured, FIGURES_DIR)
    except PipelineError:
        logger.error("Pipeline stopped: it could not complete", exc_info=True)
        return 1
    except (KeyError, ValueError, TypeError, OSError):
        logger.error("Pipeline stopped because of an unexpected data or file error",
                     exc_info=True)
        return 1
    except Exception:  # last safety net so the run never ends in an unhandled traceback
        logger.error("Pipeline stopped because of an unexpected error", exc_info=True)
        return 1

    logger.info("Pipeline finished successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
