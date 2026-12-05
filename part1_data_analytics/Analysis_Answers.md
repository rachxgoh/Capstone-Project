# Part 1 – Statistical and Probability Analysis (Tasks 1–3)

All figures come from `traffic_analysis.sql` (SQLite) and were cross-checked in `stats_and_charts.py` (pandas/SciPy). The raw query output is in `sql_output.txt` and `stats_output.txt`.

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
