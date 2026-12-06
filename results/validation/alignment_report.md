# Alignment validation report

## Data quality checks (schema, ranges, duplicate keys, row counts)

- ok `stations.parquet` (stations): 53 rows
- ok `aqs_hourly.parquet` (observations): 1,542,746 rows
- ok `aqs_daily.parquet` (daily): 64,042 rows
- ok `smoke_exposure.parquet` (smoke_daily): 8,215 rows
- ok `smoke_exposure_hourly.parquet` (smoke_hourly): 197,160 rows
- SKIP `purpleair_stations.parquet`: not found
- SKIP `purpleair_hourly.parquet`: not found
- SKIP `purpleair_daily.parquet`: not found
- SKIP `purpleair_aqs_collocation.parquet`: not found
- ok `integrated_hourly.parquet` (integrated_hourly): 1,542,746 rows
- ok `integrated_daily.parquet` (integrated_daily): 64,042 rows

## Match coverage

- Monitors in `stations`: 53
- Monitors with at least one valid smoke status day: 53 of 53 (100%)
- Monitors in `stations` but absent from smoke table: 0

**Daily smoke rows by `data_status`:**

```
    window data_status  rows
  aug_2025          ok  3339
comparison          ok  1590
 june_2023          ok  3286
```

**Hourly smoke rows by `data_status` (why hours have no smoke flag):**

```
    window           data_status  rows share_of_window
  aug_2025              analyzed 38425           47.9%
  aug_2025 no_polygons_this_hour 41711           52.1%
comparison              analyzed 17331           45.4%
comparison no_polygons_this_hour 20829           54.6%
 june_2023              analyzed 41446           52.6%
 june_2023 no_polygons_this_hour 37418           47.4%
```

- Hourly rows with smoke status unknown (null `smoke_main`): 50.7%. These hours fall outside every timed HMS polygon, so they are 'unknown', not 'no smoke', and must be excluded from inside/outside comparisons.

- AQS monitor-days inside role 2's date windows: 6,752; with a smoke row: 6,752 (100.0%); without: 0

## Reconciliation: our daily means vs EPA's daily file

- Our daily rows: 64,042; EPA reference rows: 64,048 (0 duplicate station-days dropped from the reference)
- Matched station-days: 64,042
- In ours only: 0; in EPA's only: 6 (cause not checked here; one candidate is days our 75%-of-hours rule excluded)
- Mean absolute difference: 0.049 ug/m3; median: 0.050; max: 3.35
- Within 0.5 ug/m3: 99.86% of matched days
- Exact match after truncating ours to 0.1 ug/m3 (EPA's rounding convention): 99.75% of matched days
- Correlation: 0.99998
- Days differing by more than 0.5: 89 (listed in `reconciliation_diffs.csv`)

## Checked examples

- Drew 50 monitor-days (5 per window and group, seed 320) into `checked_examples.csv`. Open each in role 2's plot, then fill in `manual_check` (agree / disagree) and `notes`.
- Hand-entered answers kept from the existing file: 0
