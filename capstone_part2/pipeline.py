"""
Part 2 – Task 1: reproducible traffic data pipeline.

How to run:

    1. load the raw CSV
    2. validate the schema (expected columns)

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

import pandas as pd

logger = logging.getLogger(__name__)

# Settings
BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
RAW_CSV = BASE_DIR.parent / "part1_data_analytics" / "Metro_Interstate_Traffic_Volume.csv"
LOG_FILE = BASE_DIR / "pipeline.log"

EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]
TEXT_COLUMNS = ["holiday", "weather_main", "weather_description"]
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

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

    for name in (__name__,):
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
