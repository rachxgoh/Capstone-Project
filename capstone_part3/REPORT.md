# Part 3 Report – Machine Learning for I-94 Traffic

Part 3 uses the cleaned data from Part 2 (`capstone_part2/data/traffic_clean_features.csv`): 48,187 hours of westbound I-94 traffic, weather and holidays from October 2012 to September 2018. Every number below comes from a file in `results/` or `logs/`.

**About the "accident risk" label:** the dataset has no accident records. As the brief instructs, we made a stand-in (proxy) label: an hour is **high risk** when traffic is heavy (High or Severe) **and** the weather is severe (thunderstorm, snow, squall) or visibility is poor (mist, fog, haze, smoke). It shows how a classifier is built. It does **not** predict real accidents. 5,438 of 48,187 hours (11.3%) are high risk.

## How the data was set up

- **Inputs (26 features), shared by both supervised models:**
  - time: hour, day of week, weekend flag
  - cyclical versions of hour and day of week (sin/cos), so 23:00 sits next to 00:00
  - holiday flag
  - weather: type, temperature, cloud, rain, snow
- **Split by time,** so models are always tested on later data than they learned from:
  - training: before 2017
  - test: January–June 2017
  - "live" data: July 2017 onward, kept for monitoring
- **No cheating:** the risk model never sees the traffic count, because the label is built from it.

## Task 1 – Supervised models

Each task compares a simple model with a stronger one (gradient boosting). Test results (`results/supervised_metrics.csv`):

**Predicting high-risk hours** (all scores: higher is better)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression (simple) | 0.9696 | 0.8127 | **0.9770** | 0.8873 | 0.9960 |
| Gradient Boosting | **0.9914** | **0.9550** | 0.9755 | **0.9652** | **0.9993** |

**Predicting traffic volume**

| Model | MAE (average error, cars/hour; lower is better) | R² (share of variation explained; higher is better) |
|---|---|---|
| Linear Regression (simple) | 802.7 | 0.7267 |
| Gradient Boosting | **225.7** | **0.9674** |

- Gradient boosting wins both. Traffic rises and falls through the day in a curve, and a straight-line model can't follow it.
- The risk score is high partly because the model can see the weather, which is half of the label. **A high score on a stand-in label is not proof of predicting accidents.**

## Task 2 – Finding patterns without labels

**Grouping similar hours (K-means, 4 groups)** (`results/kmeans_cluster_profiles.csv`)

| Group | Average traffic | What it is |
|---|---|---|
| 0 | 1,425 | Weekday nights |
| 1 | 2,536 | Weekends |
| 2 | 4,970 | Weekday daytime in bad weather: 56.7% of these hours are high risk |
| 3 | 5,170 | Weekday daytime in good weather: the busiest |

Groups 2 and 3 have almost the same traffic. Weekday daytime is busy whatever the weather.

**"If this, then that" rules (association rules)**

Each hour was described by its time of day, day type and weather, and we looked for rules that predict the congestion level. We found 216 rules. The top ones by lift (`results/association_rules_top.csv`; lift = how many times more likely than in an average hour):

| Rule | Lift | Plain language |
|---|---|---|
| Weekend + night (0–5) + low visibility → Low | 3.65 | Weekend nights in mist or fog are quiet 91% of the time. |
| Weekend + night (0–5) → Low | 3.54 | Weekend nights are quiet 89% of the time. |
| Weekday + morning rush (6–9) + rain → Severe | 3.54 | A rainy weekday morning rush is Severe 88% of the time. |
| Weekday + morning rush (6–9) + clear → Severe | 3.51 | A **clear** weekday morning rush is Severe almost as often (88%). |

The rain and clear rules are nearly the same, so the time of day drives congestion much more than the weather does. This matches Parts 1 and 2.

## Task 3 – Deep learning, explained

- **LSTM** (a neural network for sequences): it looks at the last 24 hours and predicts the next hour's traffic.
- **Comparison:** a gradient-boosting model given the same past hours.

| Next-hour model (`results/deep_learning_metrics.csv`) | Average error | Training time |
|---|---|---|
| LSTM | 196.9 | 10.6 s |
| Gradient boosting | **158.6** | **1.7 s** |

**Why it predicts what it does (SHAP).** An LSTM is hard to explain, so SHAP was run on the gradient-boosting model, which solves the same problem (`results/shap_importance.csv`, `figures/shap_summary.png`):
- **Traffic one hour ago matters most** (average effect 1,596.6 cars), followed by the time of day.
- Weather flags barely matter (4.1 or less).

## Task 4 – Advanced technique: MLflow

MLflow is a logbook for models.

- **Why we chose it:** the brief recommends it, and it also covers the tracking and versioning needed in Task 6.
- **How it was used:** every training run saves its settings, scores and the model itself into four experiments (supervised classification, supervised regression, deep learning, monitoring), stored in `mlflow.db` and `mlruns/`.
- **Value it adds:** results can be traced and repeated, versions can be compared side by side, and the best version is tagged **champion**. The recommender and API always load the champion, so a better model can replace it without code changes.
- **Limitations:**
  - It runs on one computer only.
  - Its saved file paths only work on this machine, so another computer must re-train first.
  - It records results but doesn't judge them.

## Task 5 – Travel-time recommender

`recommender.py` suggests **when** to travel (the data covers one road, so it can't suggest routes). You give the day type, the weather and the hours you could travel. It predicts each hour's traffic and names the quietest and busiest times (`logs/recommender.log`). Examples:
- **Weekday, clear, 9 am–3 pm:** travel 10–11 am. That's about 21% less traffic than 3–4 pm.
- **Weekday, clear, 7 am–7 pm:** travel at 7 pm rather than 4 pm, for about 46% less traffic.
- **In snow or fog:** it adds a warning that busy hours in that weather count as high risk.

## Task 6 – MLOps and deployment

- **Versions** (`results/model_versions.csv`):
  - `high_risk_classifier`: v1 Logistic Regression (F1 0.8873); v2 Gradient Boosting (F1 0.9652, champion)
  - `traffic_volume_regressor`: v1 Linear Regression (MAE 802.7); v2 Gradient Boosting (MAE 225.7, champion)
  - `traffic_lstm`: v1, the LSTM
- **Tracking:** MLflow records the parameters, metrics, model versions and experiments, as in Task 4.
- **Deployment:** `api/app.py` is a small web service.
  - You send the hour, day and weather, and it returns predicted traffic and a congestion level. Example: 8 am on a rainy Wednesday at 12 °C → 5,854 cars/hour, Severe.
  - Bad input is rejected and logged.
- **Monitoring and alerts:** `monitoring.py` checks each "live" month and marks it **PASS** or **ALERT** (`results/monitoring_report.csv`, `figures/monitoring_dashboard.png`). A month gets an ALERT if:
  - the model's error is more than 1.25 × the test error (above 282.2), or
  - the temperature or weather mix looks very different from the same month in training.
- **Result:** 10 of 15 months got an ALERT.
  - The error alerts all fall in winter and early spring. The worst was April 2018 (error 412.3, 1.83 × normal).
  - Fix: re-train with more winter data.

## Recommendations for the mobility team

1. **Plan around the clock, not the weather.** Focus on the weekday morning and 4 pm peaks.
2. **Use the recommender to nudge off-peak travel.** For example, 7 pm has about 46% less traffic than 4 pm.
3. **Treat bad-weather weekday daytime as the top risk window.** 56.7% of these hours are high risk, against 4.6% at most in any other group. Check this against real crash data before relying on it.
4. **Keep the monthly PASS/ALERT check running**, and re-train if the winter alerts continue.
