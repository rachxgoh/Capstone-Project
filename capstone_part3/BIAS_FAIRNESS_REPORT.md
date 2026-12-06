# Bias and Fairness Report – Part 3

This report looks at the limits of the data, the risks of the stand-in "accident risk" label, where the models are less accurate, and what should be in place before anyone relies on them. Numbers come from `results/`, `logs/`, Part 2's `pipeline.log` and Part 1's `sql_output.txt`.

## 1. Gaps in the data

- **One sensor, one direction.** All data comes from a single westbound I-94 counter. The results say nothing about other roads or the eastbound direction.
- **Missing time.** The sensor was offline for 307 days up to June 2015 (Part 2 `pipeline.log`), so 2014–2015 is under-represented.
- **Odd days kept in.** 3 days have average traffic below 500 cars/hour, probably closures or sensor faults (Part 2 `pipeline.log`).
- **Repeated hours.** The same hour appears once per weather type (7,612 extra rows, `logs/deep_learning.log`), so some hours count more than once.
- **Rare weather.** Squall has only 4 hours and Smoke only 20 (Part 1 `sql_output.txt`), so predictions for them rest on almost no data.
- **Few holidays.** The test set has only 132 holiday hours, and local events, school holidays and roadworks aren't in the data at all.

## 2. Risks of the stand-in (proxy) label

There was no accident data. As the brief instructs, an hour is labelled **high risk** when traffic is heavy **and** the weather is severe or visibility is poor. 11.3% of hours are high risk.

- **It isn't about accidents.** It marks busy hours in bad weather, not crashes. Calling it "accident likelihood" could mislead decision-makers.
- **It's partly circular.** The weather is both part of the label and an input to the model. So the very high score (F1 0.9652) mostly shows the model learned the rule, not that it can predict real risk.
- **It ignores quiet hours.** A quiet hour can never be high risk, so dangerous night-time snow is always "not high risk".
- **Its cut-offs are arbitrary.** For example, mist counts as risky but heavy rain doesn't.

**What to do:** always call it a *proxy* risk score, and replace it with real crash records before any real use.

## 3. Where errors are uneven

Test-set errors of the best models, by group (`results/error_by_group.csv`):

| Group | Traffic error (MAE, cars/hour) | Share of high-risk hours caught | False alarms |
|---|---|---|---|
| Weekday | 201.6 | 98.7% | 0.5% |
| **Holiday** | **515.9** | 100% | **6.1%** |
| **Snow** | **318.6** | 97.0% | 5.0% |
| Rain/Drizzle | 177.5 | – | 0.0% |
| **Evening (7–11 pm)** | 276.7 | **33.3%** | 0.8% |

- **Holidays are the least accurate,** with errors more than double those on weekdays. Holiday travellers get the least reliable advice.
- **Snow is the hardest weather**, which is exactly when good information matters most.
- **Most high-risk evening hours are missed** (only 1 in 3 caught, out of 18 such hours).
- **False alarms cluster on holidays and in bad weather**, which can make staff start ignoring them.
- **Errors change through the year.** Monitoring found higher errors in winter and spring, up to 1.83 × normal in April 2018 (`results/monitoring_report.csv`).

**What to do:** report accuracy per group, not just overall; collect more holiday and snow data or flag those predictions as less certain; keep the monthly PASS/ALERT check running.

## 4. Governance: checks before trusting a model

1. **Test against real outcomes:** real crash data for the risk model, and other sensors for the traffic model.
2. **A person approves each new champion model,** looking at the per-group errors, not just the best overall score.
3. **Trial run first:** run the API alongside current practice for a few months before acting on it.
4. **Every ALERT has an owner** who investigates it, plus a clear rule for when to re-train or roll back to an older version.
5. **Be open about limits** (one road, proxy label), and use SHAP so staff can question a prediction.
6. **Privacy:** the data is traffic counts with no personal data. Any GPS or camera data in future would need a privacy review first.

## 5. Sustainability: cost vs benefit

| Model | Training time | Accuracy |
|---|---|---|
| Simple models (Task 1) | 0.02–0.11 s | Lowest (MAE 802.7; F1 0.8873) |
| Gradient boosting (Task 1) | 1.0–1.35 s | Best supervised (MAE 225.7; F1 0.9652) |
| LSTM (Task 3) | 10.6 s | MAE 196.9 |
| Gradient boosting on past hours (Task 3) | 1.7 s | **MAE 158.6** |

(Times from `results/supervised_metrics.csv` and `results/deep_learning_metrics.csv`; they vary slightly between runs.)

- **The deep model cost more and did worse here.** The LSTM took about 6 times longer to train and was less accurate, so the tree model is the greener choice for this data.
- **Compute was kept low:** everything runs on a laptop CPU with no GPU, and SHAP used a 2,000-row sample.
- **Storage grows:** MLflow keeps every model version, so old ones should be cleared out regularly.
- **Wider effect:** shifting trips off-peak could cut congestion and emissions. But if everyone moves to the same "quiet" hour, the peak just moves, so this should be monitored.
