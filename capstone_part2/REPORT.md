# Part 2 Report – Reproducible Traffic Analytics Pipeline

All numbers below come from `pipeline.log` (a normal run of `python3 pipeline.py`) or from the saved figures.

## 1. Methodology

**Pipeline (Task 1).** `pipeline.py` reads the raw Part 1 CSV inside `try/except`, catching specific errors (file not found, permission, encoding, empty file, parse error) instead of using a bare `except`. Before any processing it checks that all 9 expected columns are present. Each cleaning rule then runs as a separate function with its own log message:

| Issue (found in Part 1) | Action | Rows affected |
|---|---|---|
| Same label in different cases ("Sky is Clear" / "sky is clear") | Lower-cased `weather_description` | 1,730 |
| Text "None" in `holiday` | Relabelled to "No Holiday" (it means "not a holiday", not missing) | 48,143 |
| Exact duplicate rows | Dropped | 17 |
| Several weather rows in the same hour | Kept: real readings, not errors | 7,612 |
| Temperature of 0 K (sensor error) | Replaced with that month's median temperature | 10 |
| Rainfall of 9,831 mm in one hour | Replaced with that month's median rainfall | 1 |
| Sensor offline (10 days in 2013; 307 days ending 11 Jun 2015) | Logged, kept | – |
| Days averaging under 500 vehicles/hour (incl. 23 Jul 2016) | Logged, kept | 3 days |

Outliers are imputed **month by month**: a loop fills each bad value with the median of that month's valid readings (e.g. Jan 2014), not one overall average. The cleaned data has 48,187 rows (from 48,204).

**Feature engineering (Task 2).** `feature_engineering.py` expands the data from 9 to 34 columns:
- **Time:** hour, day of week, weekend flag, sine/cosine encodings of hour and day of week, and a holiday flag covering the whole holiday date
- **Weather:** 11 one-hot weather columns, plus precipitation, low-visibility and severe-weather flags
- **Scaled:** temperature (z-score) and cloud cover (min-max 0–1)
- **Target:** `congestion_category`

The target splits traffic volume at its quartiles: Low ≤ 1,192.5, Medium ≤ 3,379, High ≤ 4,933, Severe above that (figure 2). This gives four near-equal groups of about 12,000 rows each.

**Logging.** Logging is set up only in the entry points. It writes to the console and `pipeline.log` with timestamp, level, module and message:
- DEBUG: intermediate values such as quartile thresholds and monthly medians (shown only with `--debug`)
- INFO: milestones
- WARNING: every changed or dropped row, with count and reason
- ERROR: failures, with `exc_info=True`

**Mini app (Task 4).** `mini_app/traffic_app.py` has three commands:
- `lookup`: one hour's traffic and weather
- `peak`: busiest hours, for weekdays or weekends
- `compare`: weekday vs weekend

It logs each command and its arguments at INFO. Invalid input, such as a malformed date, gives a clear ERROR instead of a traceback.

## 2. Findings from the visualisations (Task 3)

**Figure 1 – Average traffic by hour: weekday vs weekend.** Weekdays peak twice, around 7:00 and highest at **16:00 (6,189 vehicles/hour)**. Weekends build to a flat midday plateau, peaking at **12:00 (4,372)**. After about 19:00 the two lines are almost identical. This confirms Part 1: time of day and day type drive congestion, so commuter-hour measures matter most.

**Figure 2 – Distribution of hourly traffic with the congestion cut-offs.** The distribution has two humps: quiet night hours below about 1,000 vehicles, and busy daytime hours around 4,500–5,000. "Severe" (above 4,933) is the busiest quarter of all hours. With two humps, a single average is misleading, so a category target suits modelling.

**Figure 3 – Congestion category share by weather condition.** Among common conditions, the share of Severe hours ranges only from **18.4% (Snow)** to **29.1% (Clouds)**. That is small next to the weekday–weekend gap in figure 1, and it matches Part 1's weak temperature link (r = 0.13). Weather is also tied to time of day (fog and mist occur more at night, when traffic is low anyway), so these differences don't show that weather causes congestion.

## 3. Implications and next steps

- Congestion is mainly a **weekday rush-hour** problem.
- **Limitations:**
  - one sensor on one road
  - long data gaps
