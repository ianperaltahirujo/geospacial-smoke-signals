# geospacial-smoke-signals
Fusing EPA monitors, NOAA HMS smoke plumes, and corrected PurpleAir sensors to map and predict wildfire smoke PM2.5 in Pennsylvania.

## Role 1: EPA AQS Monitor Pipeline (`aqs_pipeline.py`)

### Requirements
- Python 3.10+
- `pandas`, `numpy`, `pyarrow`

### How to Run
```bash
pip install pandas numpy pyarrow
python aqs_pipeline.py
```

### What It Does
1. Runs automated unit tests on EPA's 2024+ PM2.5 AQI breakpoints.
2. Downloads raw EPA AirData files (2022–2025 hourly `88101`, daily `88101`, and `aqs_monitors.zip`) into `data/raw/` (keep `data/raw/` git-ignored).
3. Filters to Pennsylvania (`State Code == "42"`), removes invalid/negative readings, aligns timestamps to UTC (`time_utc`) and `America/New_York` (`date_local`), and retains EPA qualifier flags (including `IF` Canadian Fire tags) in `qc_flag`.
4. Selects one primary POC per site (plus non-overlapping instrument replacements, such as site `42-069-2006` switching from POC 7 to POC 9 in April 2024) and logs all decisions.
5. Aggregates daily means (requiring at least 18 valid hours, or 75% completeness) and assigns official EPA `aqi_category` labels.

### Outputs (`data/processed/`)
- `stations.parquet`: 53 active monitors across 52 unique PA sites (for Role 2 spatial join and Role 4).
- `aqs_hourly.parquet`: 1,542,746 cleaned hourly rows matching the shared schema (for Role 4).
- `aqs_daily.parquet`: 64,015 valid daily monitor rows with `aqi_category` (for Roles 4, 5, and 6).
- `epa_daily_reference.parquet`: 64,048 deduplicated EPA `24-HR BLK AVG` daily reference rows (for Role 4 reconciliation).
- `poc_selection_log.csv`: Audit trail of primary and replacement POC selections.

### Generative AI Use Note
Generative AI was used in some of the drafting and structuring of `aqs_pipeline.py`.

## Run the Whole Pipeline (`run_pipeline.py`)

```bash
pip install -r requirements.txt
python run_pipeline.py --data-root <folder for data and output>
```

It runs the AQS pipeline, the HMS smoke join, Task 1 and the demo map, and skips
steps whose outputs already exist (`--force` redoes them). The first run downloads
about 330 MB from EPA and a few MB from NOAA. Without `--data-root`, files go in
`data/` and `output/` here, both git-ignored.

## Task 1: PM2.5 Inside vs Outside Smoke Plumes (`task1/`)

Outputs in `output/task1/`:
- `summary_daily.csv`, `summary_hourly.csv`: medians, Mann-Whitney, Cliff's delta,
  a bootstrap interval over dates, and inside vs outside at the same date or hour.
- `by_density.csv`: PM2.5 by highest HMS density class.
- `integration_value.csv`: where plume status and ground readings disagree.
- `pm25_inside_vs_outside.png`, `timeline_*.png`: figures.
- `demo_map.html`: monitors and plumes by day. Needs internet for the base map.

Task 1 reads data only through `task1/data.py`, which joins the AQS and HMS
outputs directly until the shared merged table exists.

Tests: `python -m pytest task1`
