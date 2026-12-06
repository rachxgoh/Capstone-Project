# Part 1 – Statistical and Probability Analysis (Tasks 1–4)

Figures for Tasks 1–3 come from `traffic_analysis.sql` (SQLite). The raw query output is in `sql_output.txt`. Task 4 figures come from the Power BI dashboard and match `stats_output.txt`.

---

## Task 1: SQL-based traffic analysis

### 1.1 Loading the data
The CSV was loaded into a typed SQLite table (`traffic`) in `traffic.db`.

**Verification:**
- 48,204 rows loaded, matching the file.
- Records run from 2 Oct 2012 to 30 Sep 2018.
- `temp` is stored as a number (real) and `traffic_volume` as a whole number (integer), as expected.
- No null traffic values.

**Problems found:**
- 10 temperature readings of 0 K, which are sensor errors.
- One rainfall reading of 9,831 mm, which is impossible.
- 7,629 repeated timestamps, because some hours have more than one weather label.
- No data at all from **Aug 2014 to Jun 2015**.

### 1.2 Annual traffic trends

| Year | Total volume | Change vs previous year | % change | Direction | Hours recorded | Avg per hour |
|---|---|---|---|---|---|---|
| 2012 | 8,208,767 | – | – | – | 2,103 | 3,208 |
| 2013 | 28,177,412 | +19,968,645 | +243.3% | Increase | 7,294 | 3,287 |
| 2014 | 15,731,289 | −12,446,123 | −44.2% | Decrease | 4,501 | 3,251 |
| 2015 | 14,181,206 | −1,550,083 | −9.9% | Decrease | 3,593 | 3,243 |
| 2016 | 29,494,821 | +15,313,615 | +108.0% | Increase | 7,838 | 3,169 |
| 2017 | 35,428,156 | +5,933,335 | +20.1% | Increase | 8,713 | 3,341 |

**Observations:**
1. **The big swings in totals come from missing data, not from changes in traffic.** 2012 only starts in October, and the sensor was offline from Aug 2014 to Jun 2015. That is why volume in 2014 and 2015 look low and 2013 but 2016 look like huge spikes. The yearly total mostly reflects how many hours were recorded.
2. **Average traffic per hour has been very stable,** at about 3,170–3,340 vehicles every year. Demand on this road has stayed roughly flat.
3. **2017 is the most reliable year** (8,713 of 8,760 possible hours recorded) and has the **highest average, 3,341 per hour, 5.4% above 2016**. This is the only real sign of growing demand.

### 1.3 Temperature around holidays

| Holiday | Date | Avg temp | Min–max temp | Avg traffic |
|---|---|---|---|---|
| New Year's Day 2015 | 1 Jan 2015 | *no data (sensor gap)* | – | – |
| New Year's Day 2016 | 1 Jan 2016 | −6.1 °C | −9.2 to −1.2 °C | 1,815 |
| New Year's Day 2017 | 1 Jan 2017 | −3.1 °C | −5.4 to −1.3 °C | 2,128 |
| New Year's (observed) 2017 | 2 Jan 2017 | −0.9 °C | −2.7 to −0.1 °C | 2,376 |
| Labor Day 2015 | 7 Sep 2015 | 22.2 °C | 18.7 to 26.5 °C | 2,430 |
| Labor Day 2016 | 5 Sep 2016 | 21.6 °C | 18.7 to 24.8 °C | 1,868 |
| Labor Day 2017 | 4 Sep 2017 | 17.5 °C | 11.8 to 23.1 °C | 2,526 |

**Year-on-year changes:**
- **New Year's Day** was 3.0 °C warmer in 2017 than in 2016. There is no data for 2015.
- **Labor Day** cooled slightly from 2015 to 2016 (−0.6 °C), then dropped sharply in 2017 (−4.1 °C), making it the coolest of the three.

**Is this relevant to traffic?** Not much. Holiday traffic (about 1,800–2,500 vehicles per hour) is 31–46% lower than a normal weekday in the same month (about 3,200–3,700), whatever the temperature. Labor Day 2017 was the coolest yet had the highest holiday traffic, which is the opposite of what we would expect if temperature were driving it. The holiday itself drives traffic, not the weather.

---

## Task 2: Descriptive statistics and correlation

### 2.1 Traffic volume statistics

| Statistic | Value |
|---|---|
| Mean | **3,259.82** vehicles/hour |
| Median | **3,380** |
| Standard deviation | **1,986.86** |
| Variance | **3,947,615.32** |
| Range | **7,280** (min 0, max 7,280) |

**What these numbers tell us:**
- **A typical hour carries about 3,300 vehicles.** The mean is slightly *below* the median because many quiet overnight hours (fewer than 1,000 vehicles) pull the average down.
- **Traffic is very variable.** The standard deviation is about 61% of the mean. This is not random noise: traffic swings between near-empty nights and rush-hour peaks every day.
- **The range of 0 to 7,280 is inflated by errors.** Zero readings come from the 23–24 Jul 2016 outage or closure.

### 2.2 Correlation: temperature vs traffic volume
**Pearson r = 0.13** (0.13 with or without the ten 0 K errors). r² = 0.018.

- **Direction:** positive. Warmer hours tend to have slightly more traffic.
- **Strength:** **very weak.** Temperature explains under 2% of the differences in traffic.
- **Why correlation does not necessarily imply causation:**
Correlation only shows that two things move together, not that one causes the other. Here, a third factor affects both temperature and traffic: time of day. Daytime is warmer than night. Daytime is also busier, because people commute and travel during the day. So warm hours look busier because they're daytime hours, not because warmth makes people drive. Season works the same way.

---

## Task 3: Probability and congestion (congestion = more than 5,500 vehicles)

### 3.1 Basic probability

| Probability | Value |
|---|---|
| P(Congestion) | **0.1473** |
| P(Clear weather) | **0.2778** |
| P(Congestion AND Clear) | **0.0366** |

### 3.2 Conditional probability

| Probability | Value |
|---|---|
| P(Clear \| Congestion) | **0.2483** |
| P(Temp > 292 K \| Congestion) | **0.2630** |

**Independence test:**
If congestion and clear weather were independent, P(A ∩ B) = P(A) × P(B).
- P(Congestion ∩ Clear) = 0.0366
- P(Congestion) × P(Clear) = 0.1473 × 0.2778 = 0.0409

The two values are not equal, so they are not independent.

**Odds ratio (clear vs cloudy):**

| Weather | Congested hours | Not congested | Odds of congestion |
|---|---|---|---|
| Clear | 1,763 | 11,628 | 0.1516 |
| Clouds | 2,592 | 12,572 | 0.2062 |

Odds ratio = 0.1516 ÷ 0.2062 = 0.735. Clear hours have about 26% lower odds of congestion than cloudy hours.

**Rush hour (6–8 am and 3–5 pm) by weather:**

| Weather | % of hours in rush hour | % congested within rush hours |
|---|---|---|
| Clear | 21.5% | 54.7% |
| Clouds | 26.9% | 57.8% |

**Weekday vs weekend:**

| Day type | % congested |
|---|---|
| Weekday | 20.4% |
| Weekend | 0.4% |

What the probability analysis suggests: Weather has only a small link to congestion. Most of the link is referring to time of day. Clear skies are more common at night: only 21.5% of clear hours fall in rush-hour periods, compared with 26.9% of cloudy hours. If we look only at rush hours, congestion rates are almost the same (clear 54.7%, cloudy 57.8%).

The real drivers are time and day:
- 61% of hours at 7 am are congested.
- 64% of hours at 4 pm are congested.
- 0% of hours between 7 pm and 5 am are congested.
- Weekdays are congested 20.4% of the time, compared with 0.4% at weekends.

Weather should be treated as a minor adjustment, not a main predictor.

---

## Task 4: Power BI traffic intelligence dashboard

### 4.1 Data quality and preparation

| Check | Result |
|---|---|
| Rows × columns | **48,204 rows × 9 columns** (raw). 14 columns after adding Hour, Temp_C, Traffic Category, Year and Date. |
| Null/missing values | **No empty cells** in any column. `holiday` says "None" in 48,143 rows, which means "not a holiday", not missing data. Two kinds of impossible values were treated as missing: **10 rows** with `temp` = 0 K (sensor error) and **1 row** with `rain_1h` = 9,831 mm. |
| Data types | Text: holiday, weather_main, weather_description. Decimal: temp, rain_1h, snow_1h. Whole number: clouds_all, traffic_volume. Date/Time: date_time. |

**New columns:**
- **Hour** was extracted from date_time.
- **Temp_C** = temp − 273.15. The 10 readings at 0 K were blanked.
- **Traffic Category:** Low below 4,500, Medium 4,500–5,500, High above 5,500. The split is 64.8% Low, 20.5% Medium, 14.7% High.

### 4.2 Dashboard analysis

**A. Daily traffic trends (2015–2017)**
- Traffic follows a weekly zig-zag: high on weekdays and low at weekends, with dips on holidays.
- 2015 starts on 11 June 2015 because of the data gap.
- Traffic drops to near zero on 23–24 Jul 2016, likely a road closure or sensor outage.

**B. Average traffic by hour (2017)**
- There are two rush-hour peaks:
  - **Morning:** 07:00, about 4,880.
  - **Evening:** 16:00, about 5,798. This is above the 5,500 congestion line.
- The quietest hour is 03:00, about 382.

**C. Weather impact**

| Question | Answer |
|---|---|
| Highest average traffic | **Clouds, 3,618** |
| Lowest average traffic | **Squall, 2,062** |
| Difference | **1,557** |

Squall covers only 4 hours, so its value is unreliable. Among weather types with at least 100 hours, the lowest is **Fog, 2,704**, a difference of **915**.

**D. Temperature and traffic**
- **Visible relationship:** only a weak positive one (r = 0.13). Every temperature has both low traffic (night) and high traffic (rush hour).
- **Higher-traffic temperature range:** average traffic is highest between **25 and 35 °C**: 4,404 vehicles/hour at 25–30 °C and 4,781 at 30–35 °C.
  - Between −20 and 20 °C it stays fairly flat, at about 2,960–3,290.
  - Below −25 °C it falls to 1,910.
  - Warm hours are mostly daytime hours, so part of this is a time-of-day effect.
- **Notable outliers:**
  - 10 readings at 0 K (−273 °C). These were removed during data preparation.
  - A cluster of near-zero traffic on 23–24 Jul 2016.
