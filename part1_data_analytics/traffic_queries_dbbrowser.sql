-- DB Browser version: analysis queries only (data must already be in the traffic table).
-- Highlight ONE query and press Cmd+Return to run just that query.

-- ---------------------------------------------------------------------
-- TASK 1.1  Load and verify
-- ---------------------------------------------------------------------
-- Verify the load: row count, date range, sample rows
SELECT COUNT(*)            AS total_rows,
       MIN(date_time)      AS first_record,
       MAX(date_time)      AS last_record,
       COUNT(DISTINCT date_time) AS distinct_hours
FROM traffic;

SELECT * FROM traffic LIMIT 5;

-- Data types stored correctly? (should be real / integer, not text)
SELECT typeof(temp) AS temp_type, typeof(traffic_volume) AS volume_type,
       COUNT(*) AS n
FROM traffic GROUP BY 1, 2;

-- Missing / suspicious values
SELECT SUM(holiday = 'None')        AS non_holiday_rows,
       SUM(temp = 0)                AS temp_zero_kelvin,     -- sensor errors
       SUM(rain_1h > 100)           AS rain_outliers,        -- 9,831 mm value
       SUM(traffic_volume IS NULL)  AS null_volume
FROM traffic;

-- ---------------------------------------------------------------------
-- TASK 1.2  Annual traffic trends (2012–2017)
-- ---------------------------------------------------------------------
WITH yearly AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           SUM(traffic_volume)                       AS total_volume,
           COUNT(DISTINCT date_time)                 AS hours_recorded,
           ROUND(AVG(traffic_volume), 0)             AS avg_hourly_volume
    FROM traffic
    WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
    GROUP BY year
)
SELECT year,
       total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY year)          AS change_vs_prev_year,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY year))
             / LAG(total_volume) OVER (ORDER BY year), 1)              AS pct_change,
       CASE WHEN total_volume > LAG(total_volume) OVER (ORDER BY year) THEN 'Increase'
            WHEN total_volume < LAG(total_volume) OVER (ORDER BY year) THEN 'Decrease'
            ELSE '-' END                                               AS direction,
       hours_recorded,
       avg_hourly_volume
FROM yearly
ORDER BY year;

-- Data coverage by month (explains the 2014–2015 gap)
SELECT strftime('%Y-%m', date_time) AS month, COUNT(*) AS rows
FROM traffic
WHERE date_time BETWEEN '2014-07-01' AND '2015-07-31'
GROUP BY month ORDER BY month;

-- Explain at least two meaningful observations about traffic volume trends:
-- 1) The yearly totals are distorted by missing data. The large swings (+243%, −44%, +108%) follow the number of hours recorded, not real changes in traffic.
-- E.g. From 2012 to 2013, the traffic volume increased by 243%. The data only starts on 2 October 2012, so 2012 has about 3 months of data while 2013 has nearly a full year.
-- From 2013 to 2014, the traffic volume fell by 44%. Data is missing from mid-August to December.
-- From 2014 to 2015, the traffic volume fell by 10%. Data is missing from January to most of June.
-- From 2015 to 2016, the traffic volume increased by 108%. Data is missing for half a year, so 2016 looks double by comparison.
-- 2) Underlying traffic demand is stable but rising slightly. Average hourly volume stays at about 3,170–3,340 every year, with 2017 the highest at 3,341 (+5.4% on 2016).

-- ---------------------------------------------------------------------
-- TASK 1.3  Temperature around New Year's Day and Labor Day (2015–2017)
-- The holiday label is only set on the midnight row, so we take the whole
-- calendar day of each holiday (and the day before/after for context).
-- Note: 2017 New Year's was observed on Mon 2 Jan; no data exists for Jan 2015.
-- ---------------------------------------------------------------------
WITH holiday_days AS (
    SELECT 'New Years Day' AS holiday, '2015-01-01' AS day UNION ALL
    SELECT 'New Years Day', '2016-01-01' UNION ALL
    SELECT 'New Years Day', '2017-01-01' UNION ALL
    SELECT 'New Years Day (observed)', '2017-01-02' UNION ALL
    SELECT 'Labor Day',     '2015-09-07' UNION ALL
    SELECT 'Labor Day',     '2016-09-05' UNION ALL
    SELECT 'Labor Day',     '2017-09-04'
)
SELECT h.holiday,
       h.day,
       COUNT(t.date_time)                       AS hourly_rows,
       ROUND(AVG(t.temp) - 273.15, 1)           AS avg_temp_c,
       ROUND(MIN(t.temp) - 273.15, 1)           AS min_temp_c,
       ROUND(MAX(t.temp) - 273.15, 1)           AS max_temp_c,
       ROUND(AVG(t.traffic_volume), 0)          AS avg_traffic
FROM holiday_days h
LEFT JOIN traffic t ON date(t.date_time) = h.day AND t.temp > 0
GROUP BY h.holiday, h.day
ORDER BY h.holiday, h.day;

-- Benchmark: average traffic on normal weekdays in the same month
SELECT strftime('%Y-%m', date_time) AS month,
       ROUND(AVG(traffic_volume), 0) AS avg_weekday_traffic
FROM traffic
WHERE strftime('%Y-%m', date_time) IN ('2016-01','2017-01','2015-09','2016-09','2017-09')
  AND strftime('%w', date_time) BETWEEN '1' AND '5'
  AND holiday = 'None'
GROUP BY month ORDER BY month;

-- Identify notable year-on-year changes during New Year's Day and Labor Day and discuss whether these changes appear relevant to traffic conditions.
-- For New Year's Day:
-- 2015 can't be compared, because the sensor was offline from Aug 2014 to Jun 2015.
-- 2016 to 2017 is about 3 degrees Celsius warmer. Traffic rose slightly, from 1,815 to 2,128.
-- For Labor Day:
-- There is almost no temperature change from 2015 to 2016, but traffic fell 23%.
-- It is about 4 degrees Celsius cooler from 2016 to 2017. The biggest temperature change, but traffic rose 35%.

-- ---------------------------------------------------------------------
-- TASK 2.1  Descriptive statistics for traffic volume
-- ---------------------------------------------------------------------
WITH s AS (
    SELECT COUNT(*) AS n, AVG(traffic_volume) AS mean,
           MIN(traffic_volume) AS min_v, MAX(traffic_volume) AS max_v,
           SUM(traffic_volume * 1.0 * traffic_volume) AS sum_sq
    FROM traffic
),
med AS (
    SELECT AVG(traffic_volume) AS median FROM (
        SELECT traffic_volume FROM traffic ORDER BY traffic_volume
        LIMIT 2 - (SELECT COUNT(*) FROM traffic) % 2
        OFFSET (SELECT (COUNT(*) - 1) / 2 FROM traffic))
)
SELECT n,
       ROUND(mean, 2)                                          AS mean,
       median,
       ROUND((sum_sq - n * mean * mean) / (n - 1), 2)          AS variance_sample,
       ROUND(SQRT((sum_sq - n * mean * mean) / (n - 1)), 2)    AS std_dev_sample,
       min_v, max_v, max_v - min_v                             AS range
FROM s, med;

-- What these statistics tell you:
-- 1) A typical hour carries about 3,300 vehicles. The mean (3,260) and median (3,380) are close.
-- 2) The mean is slightly lower than the median: many quiet overnight hours (under 1,000 vehicles) pull the average down. The data is slightly skewed toward low values, so the median is a little more representative.
-- 3) Traffic is extremely variable: the standard deviation (about 2,000) is 61% of the mean, which is very high. Traffic isn't steady around 3,300. It swings between near-empty nights and rush hours of 5,000–7,000.
-- It follows a daily pattern: about 380 vehicles at 3 am and about 5,800 at 4 pm. A single average hides this, so the city should plan around peak hours, not daily averages.
-- 4) The range is inflated by errors: the minimum of 0 is unrealistic for a major interstate. These zero readings come mainly from 23–24 July 2016, when traffic dropped to almost nothing (likely a road closure or sensor fault). Normal traffic ranges from roughly 200 to 7,280. The range is therefore sensitive to outliers and should be read with care.

-- ---------------------------------------------------------------------
-- TASK 2.2  Pearson correlation: temperature vs traffic volume
-- r = (nΣxy − ΣxΣy) / √[(nΣx² − (Σx)²)(nΣy² − (Σy)²)]
-- ---------------------------------------------------------------------
SELECT 'All rows' AS sample, COUNT(*) AS n,
       ROUND((COUNT(*)*SUM(temp*traffic_volume) - SUM(temp)*SUM(traffic_volume)) /
             SQRT((COUNT(*)*SUM(temp*temp) - SUM(temp)*SUM(temp)) *
                  (COUNT(*)*SUM(traffic_volume*1.0*traffic_volume) - SUM(traffic_volume)*1.0*SUM(traffic_volume))), 4) AS pearson_r
FROM traffic
UNION ALL
SELECT 'Excluding 0 K errors', COUNT(*),
       ROUND((COUNT(*)*SUM(temp*traffic_volume) - SUM(temp)*SUM(traffic_volume)) /
             SQRT((COUNT(*)*SUM(temp*temp) - SUM(temp)*SUM(temp)) *
                  (COUNT(*)*SUM(traffic_volume*1.0*traffic_volume) - SUM(traffic_volume)*1.0*SUM(traffic_volume))), 4)
FROM traffic WHERE temp > 0;

-- Interpret the direction and strength of the relationship:
-- r² = 0.13² ≈ 0.017, so temperature explains only about 1.7% of the variation in traffic.
-- Direction: Positive. As temperature goes up, traffic tends to go up slightly. Warmer hours are, on average, a little busier than colder hours.
-- Strength: Very weak. At 0.13, temperature explains under 2% of the differences in traffic.

-- Explain why correlation does not necessarily imply causation:
-- Correlation only shows that two things move together, not that one causes the other.
-- Here, a third factor affects both temperature and traffic: time of day.
-- Daytime is warmer than night.
-- Daytime is also busier, because people commute and travel during the day.
-- So warm hours look busier because they're daytime hours, not because warmth makes people drive. Season works the same way.

-- ---------------------------------------------------------------------
-- TASK 3.1  Basic probability (congestion = volume > 5,500)
-- ---------------------------------------------------------------------
SELECT ROUND(AVG(traffic_volume > 5500), 4)                            AS p_congestion,
       ROUND(AVG(weather_main = 'Clear'), 4)                           AS p_clear,
       ROUND(AVG(traffic_volume > 5500 AND weather_main = 'Clear'), 4) AS p_cong_and_clear
FROM traffic;

-- ---------------------------------------------------------------------
-- TASK 3.2  Conditional probability, independence and odds ratio
-- ---------------------------------------------------------------------
WITH base AS (
    SELECT COUNT(*) AS n,
           SUM(traffic_volume > 5500)                               AS cong,
           SUM(weather_main = 'Clear')                              AS clear,
           SUM(traffic_volume > 5500 AND weather_main = 'Clear')    AS cong_clear,
           SUM(traffic_volume > 5500 AND temp > 292)                AS cong_hot,
           SUM(temp > 292)                                          AS hot
    FROM traffic
)
SELECT ROUND(1.0 * cong_clear / cong, 4)              AS p_clear_given_cong,
       ROUND(1.0 * clear / n, 4)                      AS p_clear,
       ROUND(1.0 * cong_hot / cong, 4)                AS p_hightemp_given_cong,
       ROUND(1.0 * hot / n, 4)                        AS p_hightemp,
       ROUND(1.0 * cong_clear / n, 4)                 AS p_cong_and_clear,
       ROUND((1.0 * cong / n) * (1.0 * clear / n), 4) AS p_cong_x_p_clear
FROM base;

-- Odds ratio: odds of congestion in Clear vs Clouds
WITH w AS (
    SELECT weather_main,
           SUM(traffic_volume > 5500)  AS cong,
           SUM(traffic_volume <= 5500) AS no_cong
    FROM traffic
    WHERE weather_main IN ('Clear', 'Clouds')
    GROUP BY weather_main
)
SELECT weather_main, cong, no_cong,
       ROUND(1.0 * cong / (cong + no_cong), 4) AS p_congestion,
       ROUND(1.0 * cong / no_cong, 4)          AS odds_congestion
FROM w;

SELECT ROUND( (SELECT 1.0*SUM(traffic_volume>5500)/SUM(traffic_volume<=5500) FROM traffic WHERE weather_main='Clear')
            / (SELECT 1.0*SUM(traffic_volume>5500)/SUM(traffic_volume<=5500) FROM traffic WHERE weather_main='Clouds'), 4)
       AS odds_ratio_clear_vs_clouds;

-- Supporting view: congestion rate by weather condition
SELECT weather_main, COUNT(*) AS hours,
       ROUND(AVG(traffic_volume), 0)                  AS avg_volume,
       ROUND(100.0 * AVG(traffic_volume > 5500), 1)   AS pct_congested
FROM traffic GROUP BY weather_main ORDER BY avg_volume DESC;

-- Congestion by hour of day (the real driver)
SELECT CAST(strftime('%H', date_time) AS INTEGER) AS hour,
       ROUND(AVG(traffic_volume), 0)                AS avg_volume,
       ROUND(100.0 * AVG(traffic_volume > 5500), 1) AS pct_congested
FROM traffic GROUP BY hour ORDER BY hour;

-- Rush hour (6–8 am and 3–5 pm) by weather: share of hours in rush hour,
-- and congestion rate within rush hours only
WITH t AS (
    SELECT weather_main, traffic_volume,
           CAST(strftime('%H', date_time) AS INTEGER) IN (6, 7, 8, 15, 16, 17) AS rush
    FROM traffic
    WHERE weather_main IN ('Clear', 'Clouds')
)
SELECT weather_main,
       ROUND(100.0 * AVG(rush), 1)                                          AS pct_hours_in_rush,
       ROUND(100.0 * SUM(rush AND traffic_volume > 5500) / SUM(rush), 1)    AS pct_congested_in_rush
FROM t GROUP BY weather_main;

-- Congestion rate on weekdays vs weekends
SELECT CASE WHEN strftime('%w', date_time) IN ('0', '6') THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       ROUND(100.0 * AVG(traffic_volume > 5500), 1) AS pct_congested
FROM traffic GROUP BY day_type;
