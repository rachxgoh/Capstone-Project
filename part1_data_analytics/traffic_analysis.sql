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
