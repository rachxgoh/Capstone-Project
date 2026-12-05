-- =====================================================================
-- Smart City Mobility Analytics – Part 1: SQL-Based Traffic Analysis
-- Dataset : Metro_Interstate_Traffic_Volume.csv (westbound I-94, MN)
-- Engine  : SQLite 3.35+ (uses window functions and SQRT)
-- Run     : sqlite3 traffic.db < traffic_analysis.sql
-- =====================================================================

.headers on
.mode column

-- ---------------------------------------------------------------------
-- TASK 1.1  Load the dataset
-- ---------------------------------------------------------------------
DROP TABLE IF EXISTS traffic;
CREATE TABLE traffic (
    holiday             TEXT,
    temp                REAL,      -- Kelvin
    rain_1h             REAL,      -- mm in the hour
    snow_1h             REAL,      -- mm in the hour
    clouds_all          INTEGER,   -- % cloud cover
    weather_main        TEXT,
    weather_description TEXT,
    date_time           TEXT,      -- 'YYYY-MM-DD HH:MM:SS'
    traffic_volume      INTEGER    -- vehicles per hour
);

.import --csv --skip 1 Metro_Interstate_Traffic_Volume.csv traffic

-- Verify the load: row count, date range, sample rows
SELECT '--- 1.1 Load check ---' AS section;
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
SELECT '--- 1.2 Annual traffic ---' AS section;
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
