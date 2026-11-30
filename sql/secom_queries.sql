-- SECOM SQL layer (SQLite). Table `runs` is loaded from reports/exports/runs.csv.
-- Run: python scripts/run_sql.py

-- 1. Failure rate by SPC phase (Phase I = before the detected change point)
SELECT spc_phase, COUNT(*) AS runs, SUM(fail) AS fails,
       ROUND(100.0 * SUM(fail) / COUNT(*), 2) AS fail_rate_pct
FROM runs GROUP BY spc_phase ORDER BY spc_phase;

-- 2. Failure rate by ISO-style week
SELECT strftime('%Y-%W', date) AS week, COUNT(*) AS runs, SUM(fail) AS fails,
       ROUND(100.0 * SUM(fail) / COUNT(*), 2) AS fail_rate_pct
FROM runs GROUP BY week ORDER BY week;

-- 3. Rolling 7-day failure rate and 7-day mean of T2 (window functions)
WITH daily AS (
  SELECT date, COUNT(*) AS runs, SUM(fail) AS fails,
         AVG(hotelling_t2) AS mean_t2
  FROM runs GROUP BY date
)
SELECT date, runs, fails,
       ROUND(100.0 * SUM(fails) OVER w / SUM(runs) OVER w, 2) AS fail_rate_7d_pct,
       ROUND(AVG(mean_t2) OVER w, 2) AS t2_mean_7d
FROM daily
WINDOW w AS (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
ORDER BY date;

-- 4. Days with fail rate above the overall mean + 3 sigma (binomial)
WITH tot AS (SELECT 1.0 * SUM(fail) / COUNT(*) AS p FROM runs),
daily AS (SELECT date, COUNT(*) AS n, SUM(fail) AS f FROM runs GROUP BY date)
SELECT d.date, d.n, d.f, ROUND(1.0 * d.f / d.n, 3) AS p_hat,
       ROUND(t.p + 3 * SQRT(t.p * (1 - t.p) / d.n), 3) AS ucl
FROM daily d, tot t
WHERE 1.0 * d.f / d.n > t.p + 3 * SQRT(t.p * (1 - t.p) / d.n)
ORDER BY d.date;

-- 5. Alarm burden per day by monitor period (frozen vs re-baselined limits)
SELECT monitor_period, COUNT(DISTINCT date) AS days,
       SUM(alarm_frozen_limits = 'True') AS alarms_frozen,
       SUM(alarm_rebaselined = 'True') AS alarms_rebaselined,
       ROUND(1.0 * SUM(alarm_frozen_limits = 'True') / COUNT(DISTINCT date), 2) AS frozen_per_day,
       ROUND(1.0 * SUM(alarm_rebaselined = 'True') / COUNT(DISTINCT date), 2) AS rebaselined_per_day
FROM runs GROUP BY monitor_period;
