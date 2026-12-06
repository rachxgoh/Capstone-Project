# Smart City Traffic Intelligence – Capstone Project

Smart City Mobility Analytics on the Metro Interstate Traffic Volume dataset

This project studies hourly traffic on westbound I-94 between Minneapolis and St Paul, Minnesota (USA) to find out when congestion happens, what drives it, and how a city mobility team could respond. It uses the public *Metro Interstate Traffic Volume* dataset: 48,204 hourly records from October 2012 to September 2018, with traffic volume, weather (temperature, rain, snow, cloud cover, weather type) and public holidays.

The capstone has three parts:

| Part | Topic | Status |
|---|---|---|
| 1 | Data analytics – SQL, statistics, probability, Power BI | Complete |
| 2 | Python pipeline, feature engineering, visualisations, mini-app, logging | Complete |
| 3 | Machine learning – supervised, unsupervised and deep learning, SHAP, MLflow, recommender, API, monitoring | Complete |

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
│   └── *.md / *.txt               ← answers, insights report, SQL output
├── capstone_part2/                ← Part 2: pipeline, features, figures, mini-app, logs, report
│   ├── README.md                  ← how to run Part 2 and the logging setup
│   ├── pipeline.py, feature_engineering.py, visualizations.py
│   ├── mini_app/                  ← command-line app
│   ├── figures/                   ← the three charts
│   └── pipeline.log, REPORT.md
└── capstone_part3/                ← Part 3: ML models, MLflow logs, recommender, API, monitoring, reports
    ├── README.md                  ← how to run Part 3
    ├── *.py, api/app.py           ← one script per task
    ├── mlflow.db, mlruns/         ← MLflow logs
    ├── results/, figures/, logs/
    └── REPORT.md, BIAS_FAIRNESS_REPORT.md
```

## Tools used

- SQLite and DB Browser for SQLite – database and query tool
- SQL – data loading, cleaning checks and analysis queries
- Power BI – interactive dashboard
- Python 3 with pandas, NumPy and Matplotlib – Part 2 pipeline, features, charts and mini-app
- scikit-learn, PyTorch, SHAP, mlxtend, MLflow and FastAPI – Part 3 models, explainability, tracking and deployment mock-up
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

### 2. Power BI dashboard

> Placeholder: the Power BI file (`.pbix`) will be added to `part1_data_analytics/` once it has been built (Power BI Desktop runs on Windows only).

## Key Part 1 findings

1. Congestion is a rush-hour problem. About 1 hour in 7 is congested (more than 5,500 vehicles). Congestion peaks at 7 am (61% of hours) and 4 pm (64% of hours). Weekdays are congested 20% of the time, weekends under 1%, and 7 pm–5 am is never congested.
2. Demand is stable, with a small rise in 2017. Average traffic stayed at about 3,200–3,300 vehicles per hour each year; 2017 was highest at 3,341 (+5.4%). Big swings in yearly totals come from missing data, not real change.
3. Weather matters far less than expected. Temperature has a very weak link to traffic (r = 0.13). Within rush hours, clear and cloudy weather have almost the same congestion rate (55% vs 58%). Holidays have a much bigger effect (31–46% less traffic).
4. Traffic varies hugely across the day. Mean about 3,260 vehicles per hour, standard deviation about 1,990 – nearly empty at 3 am to over capacity at 4 pm. Daily averages hide the problem.
5. Main recommendation: focus on the weekday afternoon peak (3–5 pm) – ramp metering, adaptive signals, staggered work hours – and plan staffing and roadworks around time of day, not the weather forecast.

Full details: [`part1_data_analytics/Insights_Report.md`](part1_data_analytics/Insights_Report.md) and [`part1_data_analytics/Analysis_Answers.md`](part1_data_analytics/Analysis_Answers.md).

## Assumptions and limitations

- Congestion threshold: an hour is "congested" when traffic volume is above 5,500 vehicles. Categories: Low (< 4,500), Medium (4,500–5,500), High (> 5,500).
- Data gap: the sensor was offline from about August 2014 to June 2015, so yearly totals for 2014 and 2015 are misleading. Averages per hour are used for year-to-year comparisons.
- Temperature errors: ten readings of 0 K (−273 °C) are physically impossible and are treated as errors. There is also one impossible rainfall reading.
- Duplicate timestamps: 7,629 hours appear more than once (one row per weather condition). Counts of rows are therefore not the same as counts of unique hours.
- Unusual event: near-zero traffic on 23–24 July 2016, probably a closure or sensor fault.
- Single location: the data covers one sensor on one road, so results may not apply to the whole city.

These issues are handled in the Part 2 pipeline (see below) before modelling in Part 3.

## Part 2 – Python pipeline

Full details: [`capstone_part2/README.md`](capstone_part2/README.md) (how to run, logging) and [`capstone_part2/REPORT.md`](capstone_part2/REPORT.md) (methodology and findings).

- Pipeline (`pipeline.py`): loads the raw Part 1 CSV with error handling, checks all 9 columns are present, then cleans it one logged step at a time. It standardises text labels, parses dates, drops the 17 exact duplicate rows, and replaces the ten 0 K temperatures and the 9,831 mm rain reading with that month's median. Data gaps and very low-traffic days are logged but kept. Result: 48,187 rows.
- Feature engineering (`feature_engineering.py`): grows the data from 9 to 34 columns. It adds hour, day of week, weekend and holiday flags, sine/cosine encodings of hour and day of week, one-hot weather columns, precipitation / low-visibility / severe-weather flags, scaled temperature and cloud cover, and a `congestion_category` target (Low / Medium / High / Severe, split at the traffic-volume quartiles). Running the pipeline saves the result to `capstone_part2/data/traffic_clean_features.csv` (not stored in the repo), which is the input for Part 3.
- Visualisations (`visualizations.py`): three charts in `capstone_part2/figures/`: traffic by hour on weekdays vs weekends, the traffic distribution with the congestion cut-offs, and congestion by weather condition.
- Mini-app (`mini_app/traffic_app.py`): a command-line app with three commands: `lookup` (traffic and weather for one hour), `peak` (busiest hours) and `compare` (weekday vs weekend).
- Logging: every module uses `logging.getLogger(__name__)`. The entry points write to the console and to a log file (`capstone_part2/pipeline.log`, `capstone_part2/mini_app/app.log`) in the format `timestamp | level | module | message`. DEBUG = intermediate values (only with `--debug`), INFO = milestones, WARNING = rows changed or dropped (with count and reason), ERROR = the run cannot continue.

### How to run Part 2

All Part 2 commands are run from inside the `capstone_part2` folder.

```bash
cd capstone_part2
```

```bash
pip3 install numpy pandas matplotlib
```

```bash
python3 pipeline.py
```

```bash
python3 mini_app/traffic_app.py compare
```

## Part 3 – Machine learning

Full details: [`capstone_part3/README.md`](capstone_part3/README.md) (how to run) and [`capstone_part3/REPORT.md`](capstone_part3/REPORT.md) (methodology and findings). No real accident dataset was sourced: the classification task uses the brief's documented proxy label `high_risk`.

- Supervised models: gradient boosting beat the baselines for both the proxy-risk classifier (F1 0.9652 vs 0.8873) and the traffic-volume regressor (MAE 225.7 vs 802.7 vehicles/hour).
- Unsupervised learning: four K-means clusters (weekday nights, weekends, weekday daytime in bad weather, weekday daytime in clear weather) and association rules for congestion.
- Deep learning: an LSTM predicts next-hour traffic (MAE 196.9). SHAP on a comparable tree model shows that the last hour's traffic and the time of day drive the prediction, and weather barely matters.
- MLOps: MLflow tracks experiments and model versions. The recommender suggests quieter travel windows, a FastAPI mock-up serves the champion model, and a monthly PASS / ALERT check watches for drift.
- Responsible AI: [`capstone_part3/BIAS_FAIRNESS_REPORT.md`](capstone_part3/BIAS_FAIRNESS_REPORT.md).

