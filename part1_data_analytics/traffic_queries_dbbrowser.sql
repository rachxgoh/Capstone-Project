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
