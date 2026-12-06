# Part 3 – Machine Learning and AI: Intelligent Mobility Solution

Machine-learning models, explainability, MLflow tracking, a travel-time recommender, a FastAPI deployment mock-up and a monitoring check for hourly westbound I-94 traffic. Part 3 starts from the cleaned and featured dataset made by the Part 2 pipeline.

> **Accident data: a documented proxy was used.** No real accident dataset was sourced. The classification model predicts the brief's proxy label `high_risk` (High/Severe congestion together with severe or low-visibility weather). It shows the classification workflow only; it does not predict real accidents. See [`BIAS_FAIRNESS_REPORT.md`](BIAS_FAIRNESS_REPORT.md), section 2.

Methodology and findings for Tasks 1–6: [`REPORT.md`](REPORT.md). Task 7: [`BIAS_FAIRNESS_REPORT.md`](BIAS_FAIRNESS_REPORT.md).

## Folder structure

```
capstone_part3/
├── supervised_models.py    ← Task 1 (+ Tasks 4, 6.1, 6.2): classifier and regressor, tracked in MLflow
├── unsupervised.py         ← Task 2: K-means clusters and association rules
├── deep_learning.py        ← Task 3: LSTM + SHAP on a comparable tree model
├── recommender.py          ← Task 5: travel-time recommendation command-line tool
├── api/app.py              ← Task 6.3: FastAPI deployment mock-up
├── monitoring.py           ← Tasks 6.4, 6.5: drift checks and PASS / ALERT report
├── mlflow.db, mlruns/      ← MLflow logs: experiments, runs, metrics, registered models
├── results/                ← metrics, model versions, clusters, rules, SHAP, monitoring (CSV)
├── figures/                ← K-means, LSTM, SHAP and monitoring charts
├── logs/                   ← one sample log per script
├── REPORT.md               ← final report: methodology and findings (Tasks 1–6)
├── BIAS_FAIRNESS_REPORT.md ← Task 7: bias, fairness, governance and sustainability
└── README.md
```

## Setup

Python 3.10 or newer (tested with Anaconda Python 3.13). Install the libraries once:

```bash
pip3 install numpy pandas matplotlib scikit-learn torch shap mlxtend mlflow fastapi uvicorn
```

Part 3 needs the Part 2 dataset `capstone_part2/data/traffic_clean_features.csv`, which is not stored in the repo. Create it first:

```bash
cd capstone_part2
```

```bash
python3 pipeline.py
```

```bash
cd ../capstone_part3
```

## How to run

Run every command from inside `capstone_part3/`, in this order. `supervised_models.py` must run first, because it registers the models that the other scripts load.

```bash
python3 supervised_models.py
```

```bash
python3 unsupervised.py
```

```bash
python3 deep_learning.py
```

```bash
python3 monitoring.py
```

```bash
python3 recommender.py --day-type weekday --earliest 9 --latest 15
```

Recommender options:
- `--day-type`: weekday, weekend or holiday
- `--weather`: Clear, Clouds, Rain, Snow, Mist, …
- `--earliest` / `--latest`: the earliest and latest hours you could set off
- `--window`: the length of the travel window, in hours

Start the API (it keeps running until you press Ctrl+C):

```bash
python3 api/app.py
```

Then, in a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"hour": 8, "day_of_week": 2, "is_holiday": false, "weather_main": "Rain", "temp_c": 12}'
```

Interactive API docs: http://127.0.0.1:8000/docs

Browse the MLflow experiments, runs and registered models:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Notes:
- Each run of `supervised_models.py` and `deep_learning.py` adds new model versions; the best one gets the alias `champion`.
- MLflow stores absolute file paths. On a new computer, run `supervised_models.py` again, so that the recommender, the API and monitoring load a model trained on that computer.

## Logging

- Every module uses `logging.getLogger(__name__)`.
- Handlers are set only by the script you run. They are attached to named loggers (never the root logger) and write to the console and to `logs/<script>.log`.
- Log format: `timestamp | level | module | message`.
- What the levels mean:
  - INFO: milestones, such as data loaded, a model trained or saved, or a file written.
  - WARNING: recoverable events, such as rows dropped, a fallback used, an invalid API request, or a monitoring ALERT.
  - ERROR: the run cannot continue.
- `print()` is used only for answers to the user: the recommendation, and the monitoring table.
- `recommender.log` and `api.log` are appended to, so they keep a history; the other logs start fresh on each run.
