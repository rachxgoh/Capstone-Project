# Smart City Traffic Intelligence – Capstone Project

Smart City Mobility Analytics on the Metro Interstate Traffic Volume dataset

This project studies hourly traffic on westbound I-94 between Minneapolis and St Paul, Minnesota (USA) to find out when congestion happens, what drives it, and how a city mobility team could respond. It uses the public *Metro Interstate Traffic Volume* dataset: 48,204 hourly records from October 2012 to September 2018, with traffic volume, weather (temperature, rain, snow, cloud cover, weather type) and public holidays.

The capstone has three parts:

| Part | Topic | Status |
|---|---|---|
| 1 | Data analytics – SQL, statistics, probability, Power BI | Complete |
| 2 | Python pipeline, feature engineering, visualisations, mini-app, logging | To be added |
| 3 | Machine learning – forecasting and congestion prediction | To be added |

## Repository structure

```
smart-city-traffic-capstone/
├── README.md                      ← this file
├── .gitignore
├── part1_data_analytics/          ← Part 1: SQL, statistics, charts, insights
│   ├── README.md                  ← what each Part 1 file is
│   ├── Metro_Interstate_Traffic_Volume.csv
│   ├── traffic.db
│   ├── traffic_analysis.sql
│   ├── traffic_queries_dbbrowser.sql
│   ├── stats_and_charts.py
│   ├── charts/
│   └── *.md / *.txt               ← answers, insights report, Power BI guide, outputs
├── part2_python/                  ← Part 2 (to be added)
└── part3_machine_learning/        ← Part 3 (to be added)
```

## Tools used

- SQLite and DB Browser for SQLite – database and query tool
- SQL – data loading, cleaning checks and analysis queries
- Python 3 with pandas, matplotlib and scipy – statistics, probability checks and charts
- Power BI – interactive dashboard
- Git / GitHub – version control and submission

## How to reproduce Part 1

All Part 1 commands are run from inside the `part1_data_analytics` folder.

```bash
cd part1_data_analytics
```

### 1. SQL analysis

Option A – Terminal (sqlite3): rebuilds the `traffic` table from the CSV and runs every query. Needs SQLite 3.35 or newer.

```bash
sqlite3 traffic.db < traffic_analysis.sql
```

The results match `sql_output.txt`.

Option B – DB Browser for SQLite: open `traffic.db` (the data is already loaded), go to the *Execute SQL* tab, open `traffic_queries_dbbrowser.sql`, highlight one query and press Cmd+Return (Mac) / Ctrl+Return (Windows) to run it.

### 2. Statistics, probability and charts

Install the Python libraries once, then run the script:

```bash
pip3 install pandas matplotlib scipy
python3 stats_and_charts.py
```

This prints the statistics (saved in `stats_output.txt`) and saves four preview charts to `charts/`.

### 3. Power BI dashboard

`PowerBI_Build_Guide.md` explains step by step how to build the dashboard from the CSV.

> Placeholder: the Power BI file (`.pbix`) will be added to `part1_data_analytics/` once it has been built (Power BI Desktop runs on Windows only). The PNGs in `charts/` preview the four dashboard visuals.

## Key Part 1 findings

1. Congestion is a rush-hour problem. About 1 hour in 7 is congested (more than 5,500 vehicles). Congestion peaks at 7 am (61% of hours) and 4 pm (64% of hours). Weekdays are congested 20% of the time, weekends under 1%, and 7 pm–5 am is never congested.
2. Demand is stable, with a small rise in 2017. Average traffic stayed at about 3,200–3,300 vehicles per hour each year; 2017 was highest at 3,341 (+5.4%). Big swings in yearly totals come from missing data, not real change.
3. Weather matters far less than expected. Temperature has a very weak link to traffic (r = 0.13). Within rush hours, clear and cloudy weather have almost the same congestion rate (55% vs 58%). Holidays have a much bigger effect (30–45% less traffic).
4. Traffic varies hugely across the day. Mean about 3,260 vehicles per hour, standard deviation about 1,990 – from about 380 at 3 am to over capacity at 4 pm. Daily averages hide the problem.
5. Main recommendation: focus on the weekday afternoon peak (3–5 pm) – ramp metering, adaptive signals, staggered work hours – and plan staffing and roadworks around time of day, not the weather forecast.

Full details: [`part1_data_analytics/Insights_Report.md`](part1_data_analytics/Insights_Report.md) and [`part1_data_analytics/Analysis_Answers.md`](part1_data_analytics/Analysis_Answers.md).

## Assumptions and limitations

- Congestion threshold: an hour is "congested" when traffic volume is above 5,500 vehicles. Categories: Low (< 4,500), Medium (4,500–5,500), High (> 5,500).
- Data gap: the sensor was offline from about August 2014 to June 2015, so yearly totals for 2014 and 2015 are misleading. Averages per hour are used for year-to-year comparisons.
- Temperature errors: ten readings of 0 K (−273 °C) are physically impossible and are treated as errors. There is also one impossible rainfall reading.
- Duplicate timestamps: 7,629 hours appear more than once (one row per weather condition). Counts of rows are therefore not the same as counts of unique hours.
- Unusual event: near-zero traffic on 23–24 July 2016, probably a closure or sensor fault.
- Single location: the data covers one sensor on one road, so results may not apply to the whole city.

These issues will be cleaned in the Part 2 pipeline before modelling in Part 3.

## Part 2 – Python pipeline (to be added)

<!-- TODO: Part 2 -->
- Pipeline: _how the data is loaded, cleaned and transformed – to be added_
- Feature engineering: _hour, day of week, holiday, peak-period features – to be added_
- Visualisations: _to be added_
- Mini-app: _what it does and how to run it – to be added_
- Logging: _`pipeline.log` and what it records – to be added_
- How to run: _to be added_

## Part 3 – Machine learning (to be added)

<!-- TODO: Part 3 -->
- Problem framing: _forecasting hourly volume and/or predicting congestion – to be added_
- Models: _to be added_
- Evaluation and results: _to be added_
- How to run: _to be added_

