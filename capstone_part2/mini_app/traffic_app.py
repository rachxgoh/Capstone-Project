"""
Part 2 – Task 4: mini traffic analytics command-line app.

Reads the processed dataset made by pipeline.py (data/traffic_clean_features.csv)
and answers three kinds of question:

    lookup   – traffic and weather for a specific date and hour
    peak     – the busiest hours of the day (high-traffic periods)
    compare  – weekday vs weekend traffic

Examples (run from the capstone_part2 folder):
    python mini_app/traffic_app.py lookup --datetime "2017-03-15 08:00"
    python mini_app/traffic_app.py peak --day-type weekday --top 5
    python mini_app/traffic_app.py compare

print() is used ONLY for the answers shown to the user. Everything else goes
through logging (console + mini_app/app.log).
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DATA_FILE = APP_DIR.parent / "data" / "traffic_clean_features.csv"
LOG_FILE = APP_DIR / "app.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(message)s"
DATETIME_FORMATS = ["%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H"]


class AppError(Exception):
    """A problem we can explain to the user without a traceback."""


class LoggingArgumentParser(argparse.ArgumentParser):
    """argparse that logs an ERROR (instead of only printing) on bad input."""

    def error(self, message):
        logger.error("Invalid command-line input: %s", message)
        self.print_usage(sys.stderr)
        sys.exit(2)


def setup_logging() -> None:
    """Console + app.log (appended, so it keeps a history of commands)."""
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)

    # Handlers go on this module's named logger, not the root logger.
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False


def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(DATA_FILE, parse_dates=["date_time"])
    except FileNotFoundError as err:
        raise AppError("Processed data not found. Run 'python pipeline.py' first.") from err
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        raise AppError("Processed data file could not be read. Re-run 'python pipeline.py'.") from err
    logger.info("Loaded processed data: %d rows, %d columns", df.shape[0], df.shape[1])
    return df


def parse_datetime(text: str) -> datetime:
    for fmt in DATETIME_FORMATS:
        try:
            return datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
    raise AppError(f"'{text}' is not a valid date and time. Use the format YYYY-MM-DD HH:MM, "
                   "e.g. 2017-03-15 08:00")


def filter_day_type(df: pd.DataFrame, day_type: str) -> pd.DataFrame:
    if day_type == "weekday":
        return df[df["is_weekend"] == 0]
    if day_type == "weekend":
        return df[df["is_weekend"] == 1]
    return df


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_lookup(df: pd.DataFrame, args: argparse.Namespace) -> None:
    """Traffic and weather for one specific hour."""
    when = parse_datetime(args.datetime)
    hour_start = pd.Timestamp(when).floor("h")
    rows = df[df["date_time"] == hour_start]

    if rows.empty:
        logger.warning("No record found for %s", hour_start)
        first, last = df["date_time"].min(), df["date_time"].max()
        print(f"No traffic record for {hour_start:%Y-%m-%d %H:00}.")
        print(f"Data covers {first:%Y-%m-%d} to {last:%Y-%m-%d}, with some gaps "
              "(e.g. Aug 2014 – Jun 2015).")
        return

    row = rows.iloc[0]
    weather = ", ".join(rows["weather_description"].unique())
    print(f"Traffic on {hour_start:%A %d %B %Y, %H:00}")
    print(f"  Vehicles in the hour : {int(row['traffic_volume']):,}")
    print(f"  Congestion category  : {row['congestion_category']}")
    print(f"  Weather              : {weather}")
    print(f"  Temperature          : {row['temp'] - 273.15:.1f} °C")
    print(f"  Holiday              : {row['holiday'] if row['is_holiday'] else 'No'}")


def cmd_peak(df: pd.DataFrame, args: argparse.Namespace) -> None:
    """Busiest hours of the day on average (high-traffic periods)."""
    subset = filter_day_type(df, args.day_type)
    hourly = subset.groupby("hour")["traffic_volume"].mean().sort_values(ascending=False)
    top = hourly.head(args.top)

    day_label = {"weekday": "weekdays", "weekend": "weekends", "all": "all days"}[args.day_type]
    print(f"Top {len(top)} busiest hours ({day_label}), average vehicles per hour:")
    for rank, (hour, avg) in enumerate(top.items(), start=1):
        print(f"  {rank}. {hour:02d}:00–{hour:02d}:59  {avg:,.0f}")


def cmd_compare(df: pd.DataFrame, args: argparse.Namespace) -> None:
    """Weekday vs weekend traffic."""
    print(f"{'':22}{'Weekday':>10}{'Weekend':>10}")
    stats = {}
    for label, flag in (("Weekday", 0), ("Weekend", 1)):
        part = df[df["is_weekend"] == flag]
        hourly = part.groupby("hour")["traffic_volume"].mean()
        stats[label] = {
            "avg": part["traffic_volume"].mean(),
            "severe": (part["congestion_category"] == "Severe").mean() * 100,
            "peak_hour": int(hourly.idxmax()),
        }
    wd, we = stats["Weekday"], stats["Weekend"]
    print(f"{'Average vehicles/hour':22}{wd['avg']:>10,.0f}{we['avg']:>10,.0f}")
    print(f"{'Hours rated Severe':22}{wd['severe']:>9.1f}%{we['severe']:>9.1f}%")
    print(f"{'Busiest hour':22}{wd['peak_hour']:>7d}:00{we['peak_hour']:>7d}:00")
    diff = (wd["avg"] - we["avg"]) / we["avg"] * 100
    print(f"Weekdays carry {diff:.0f}% more traffic per hour than weekends on average.")


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from err
    if not 1 <= value <= 24:
        raise argparse.ArgumentTypeError("must be between 1 and 24")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = LoggingArgumentParser(description="Query the processed I-94 traffic data.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=LoggingArgumentParser)

    p_lookup = sub.add_parser("lookup", help="traffic and weather for a specific date and hour")
    p_lookup.add_argument("--datetime", required=True, help='e.g. "2017-03-15 08:00"')
    p_lookup.set_defaults(func=cmd_lookup)

    p_peak = sub.add_parser("peak", help="busiest hours of the day")
    p_peak.add_argument("--day-type", choices=["weekday", "weekend", "all"], default="all")
    p_peak.add_argument("--top", type=positive_int, default=5, help="how many hours (1–24)")
    p_peak.set_defaults(func=cmd_peak)

    p_compare = sub.add_parser("compare", help="weekday vs weekend traffic")
    p_compare.set_defaults(func=cmd_compare)
    return parser


def main() -> int:
    setup_logging()
    args = build_parser().parse_args()
    arguments = {k: v for k, v in vars(args).items() if k not in ("command", "func")}
    logger.info("Command invoked: %s, arguments: %s", args.command, arguments)

    try:
        df = load_data()
        args.func(df, args)
    except AppError as err:
        logger.error("%s", err)
        return 1
    logger.info("Command '%s' completed", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
