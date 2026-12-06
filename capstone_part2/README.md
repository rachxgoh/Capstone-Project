# Part 2 – Python: Reproducible Traffic Analytics Pipeline

A Python pipeline that loads the raw I-94 traffic CSV from Part 1, validates and cleans it, engineers ML-ready features, saves the result for Part 3, and draws three charts. A small command-line app then answers questions about the processed data. Every step is logged.

The methodology and findings are in [`REPORT.md`](REPORT.md).

## Folder structure

```
capstone_part2/
├── pipeline.py               ← Task 1: entry point – load, validate, clean, then runs Tasks 2 and 3
├── feature_engineering.py    ← Task 2: time, weather, scaled and target features
├── visualizations.py         ← Task 3: the three Matplotlib figures
├── mini_app/
│   ├── traffic_app.py        ← Task 4: command-line app (lookup / peak / compare)
│   └── app.log               ← sample log from the app
├── figures/                  ← generated charts (3 PNGs)
├── data/                     ← created by pipeline.py (not stored in the repo)
│   └── traffic_clean_features.csv  ← cleaned + featured dataset (input for Part 3)
├── pipeline.log              ← sample log from a full pipeline run
├── REPORT.md                 ← 1–2 page methodology and findings report
└── README.md
```

The raw data is read from `../part1_data_analytics/Metro_Interstate_Traffic_Volume.csv`, so it isn't copied.

## Setup

Python 3.10 or newer. Install the libraries once:

```bash
pip3 install numpy pandas matplotlib
```

(Anaconda already includes them.)

## How to run the pipeline

Run from inside `capstone_part2/`:

```bash
cd capstone_part2
```

```bash
python3 pipeline.py
```

This creates or overwrites `data/traffic_clean_features.csv`, the three PNGs in `figures/`, and `pipeline.log`. To also see the DEBUG intermediate values (quartile thresholds, monthly medians, scaling parameters):

```bash
python3 pipeline.py --debug
```

To use a different input file: `python3 pipeline.py --input path/to/file.csv`. If the file is missing, empty or lacks a column, the pipeline logs an ERROR and exits with code 1, without crashing.

## How to run the mini app

Run `pipeline.py` first, since the app reads `data/traffic_clean_features.csv`.

| Command | What it answers |
|---|---|
| `python3 mini_app/traffic_app.py lookup --datetime "2017-03-15 08:00"` | Traffic, congestion category, weather, temperature and holiday for one hour |
| `python3 mini_app/traffic_app.py peak --day-type weekday --top 5` | The busiest hours of the day. `--day-type` is `weekday`, `weekend` or `all`; `--top` is 1–24 |
| `python3 mini_app/traffic_app.py compare` | Weekday vs weekend: average traffic, share of Severe hours, busiest hour |

`python3 mini_app/traffic_app.py --help` lists the commands. Invalid input, such as `lookup --datetime "15/03/2017"` or `peak --top 0`, gives a clear ERROR message instead of a traceback.

## Logging

| Setting | Value |
|---|---|
| Where it is configured | Only in the two entry points: `pipeline.py` (`setup_logging()`) and `mini_app/traffic_app.py`. Every module uses `logger = logging.getLogger(__name__)`. The entry point attaches its console and file handlers to these named module loggers, never to the root logger |
| Where logs go | The console **and** a file: `pipeline.log` for the pipeline (overwritten each run, so it is always a clean sample), `mini_app/app.log` for the app (appended, so it keeps a history of commands) |
| Format | `timestamp \| LEVEL \| module \| message`, e.g. `2026-12-06 01:36:10 \| WARNING  \| pipeline \| Dropped 17 exact duplicate row(s) (reason: identical in every column)` |
| Default level | INFO. `--debug` switches the pipeline to DEBUG |

What each level means here:

| Level | Used for | Examples |
|---|---|---|
| DEBUG | Internal values that help with troubleshooting. Only shown with `--debug` | Quartile thresholds, the median used for each month, z-score mean and standard deviation |
| INFO | Normal milestones | Raw file loaded (rows × columns), schema check passed, each check with nothing to fix, dataset shape before/after feature engineering, each figure saved (with path), app command and arguments |
| WARNING | Unexpected but recoverable. Always gives the row count and the reason | Duplicates dropped, values imputed, labels standardised, data gaps, unusually low-traffic days, a lookup with no matching record |
| ERROR | The program cannot carry on as planned | Missing/empty/unreadable input file or missing column (pipeline, with `exc_info=True` details), malformed date or out-of-range argument (app) |

`print()` is only used in the app, to show the answer to the user. The pipeline never uses `print()`.

## What the pipeline does

**Cleaning** (one log line per step; see `pipeline.log`):

1. Read the CSV with `keep_default_na=False`, so the text "None" in `holiday` isn't treated as missing.
2. Check that all 9 expected columns are present before doing anything else.
3. Trim spaces in text columns, make `weather_description` lower case ("Sky is Clear" → "sky is clear"), and relabel `holiday` "None" → "No Holiday".
4. Parse `date_time` with a fixed format. Rows that fail would be dropped (none did).
5. Convert numeric columns and check for missing values (none found).
6. Drop the 17 exact duplicate rows. Rows that share a timestamp but have different weather are **kept**: the source records one row per weather condition in the same hour.
7. Replace impossible readings with the **median of the same month** (year + month), worked out month by month in a loop: temperatures outside 200–330 K (the ten 0 K readings) and rainfall above 1,000 mm in an hour (the single 9,831 mm reading). Snow, cloud cover and traffic are range-checked too.
8. Log, but keep, the data gaps (e.g. Aug 2014 – Jun 2015) and days with unusually low traffic (e.g. 23 Jul 2016).

**Features** added by `feature_engineering.py` (dataset grows from 9 to 34 columns):

| Group | Columns |
|---|---|
| Time | `hour`, `day_of_week` (0 = Mon), `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` (cyclical encodings), `is_holiday` (holiday spread to all 24 hours of the date, since the label is only on the midnight row) |
| Weather | `weather_Clear` … `weather_Thunderstorm` (one-hot, 11 columns), `is_precipitation`, `is_low_visibility` (Mist/Fog/Haze/Smoke), `is_severe_weather` (Thunderstorm/Snow/Squall) |
| Scaled | `temp_scaled` (z-score), `clouds_scaled` (min-max 0–1) |
| Target | `congestion_category` |

**Congestion category logic:** `traffic_volume` is split at its quartiles (Q1, median, Q3) into **Low** (≤ Q1), **Medium** (≤ median), **High** (≤ Q3) and **Severe** (> Q3), so each band holds about a quarter of the hours. The thresholds are calculated from the data on every run (logged at DEBUG, and shown on figure 2). This is the same rule the Part 3 instructions use for the proxy accident-risk label.

## Assumptions and limitations

- Repeated timestamps are kept, so averages are per row, the same as in Part 1.
- The scaled columns use the whole dataset. In Part 3, scalers should be re-fitted on the training data only, to avoid leaking test information.
- The 1,000 mm rain and 200–330 K temperature limits are generous "physically impossible" cut-offs, not tight weather limits.
- Data covers one sensor on one road, with gaps; see the main README.
