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
3. Filters to Pennsylvania (`State Code == "42"`), removes invalid/negative readings, aligns timestamps to UTC (`time_utc`) and Eastern standard time, UTC-5 all year like EPA's days (`date_local`), and retains EPA qualifier flags (including `IF` Canadian Fire tags) in `qc_flag`.
4. Selects one primary POC per site (plus non-overlapping instrument replacements, such as site `42-069-2006` switching from POC 7 to POC 9 in April 2024) and logs all decisions.
5. Aggregates daily means (requiring at least 18 valid hours, or 75% completeness) and assigns official EPA `aqi_category` labels.

### Outputs (`data/processed/`)
- `stations.parquet`: 53 active monitors across 52 unique PA sites (for Role 2 spatial join and Role 4).
- `aqs_hourly.parquet`: 1,542,746 cleaned hourly rows matching the shared schema (for Role 4).
- `aqs_daily.parquet`: 64,042 valid daily monitor rows with `aqi_category` (for Roles 4, 5, and 6).
- `epa_daily_reference.parquet`: 64,048 deduplicated EPA `24-HR BLK AVG` daily reference rows (for Role 4 reconciliation).
- `poc_selection_log.csv`: Audit trail of primary and replacement POC selections.

### Generative AI Use Note
Generative AI was used to assist with routine file loading code, as well as explaining errors or giving debugging hints for `aqs_pipeline.py`, and editing documentation in `README.md` for clarity and formatting. All of the coding outputs were independently reviewed and tested through AQI unit tests, `schema.py` validation, and end-to-end alignment.

## Run the Whole Pipeline (`run_pipeline.py`)

```bash
pip install -r requirements.txt
python run_pipeline.py --data-root <folder for data and output>
```

It runs the AQS pipeline, the HMS smoke join, the shared tables (`integrate.py`), the alignment
checks, Task 1, the demo map and Task 2, in that order, and skips steps whose outputs already
exist (`--force` redoes them). The first run downloads
about 330 MB from EPA and a few MB from NOAA and the Census and the whole run took about 27 minutes in our test from a fresh clone (with PurpleAir included).
EPA and NOAA data are public so no key or account is needed.

The alignment checks (`validate_alignment.py`) write a report to `output/validation/`
with the schema checks, the match coverage and our daily means against EPA's, and they
stop the pipeline if a quality check fails. `checked_examples.csv` in that folder lists 50
monitor-days with columns for the hand checks, and when the checks run again they keep the
answers already entered for the same monitor-days. The filled in copy from our run is in
`results/validation/`.

PurpleAir is optional. Set `PURPLEAIR_API_KEY` to your own key and the pipeline also
pulls the sensors, runs the smoke join on them, keeps the ones inside Pennsylvania using
the Census state outline, and writes the added coverage and a second map with the sensors
to `output/purpleair/`. That folder holds PurpleAir data
so don't commit it or put it in the ZIP. Data from [PurpleAir](https://www.purpleair.com). Without `--data-root`, files go in
`data/` and `output/` here, both git-ignored.

## Task 1: PM2.5 Inside vs Outside Smoke Plumes (`task1/`)

Outputs in `output/task1/`:
- `summary_daily.csv`, `summary_hourly.csv`: medians, Mann-Whitney, Cliff's delta,
  a bootstrap interval over dates, and inside vs outside at the same date or hour.
- `by_density.csv`: PM2.5 by highest HMS density class.
- `integration_value.csv`: where plume status and ground readings disagree.
- `pm25_inside_vs_outside.png`, `timeline_*.png`: figures.
- `demo_map.html`: monitors and plumes by day. Needs internet to load the map library.

Task 1 reads data only through `task1/data.py`, which reads the AQS rows of the shared
tables `integrated_daily` and `integrated_hourly` from `integrate.py` and turns their
`smoke_status` into the inside and outside groups. A status of `unknown` or `not_assessed`
stays out of both groups.

Tests: `python -m pytest task1`

## Task 2: Next-Day AQI Class (`task2/`)

Predicts each monitor's class for tomorrow (Good, Moderate or USG+) from what is known by
the end of today. `run_pipeline.py` runs it as its last two steps: `task2_smoke` joins HMS
smoke for every day of 2022 to 2025 (about 1,460 HMS files the first time), and `task2`
fits the models (about 11 minutes on one laptop with the data already downloaded, and up to
25 on a slower one).

- Feature set A is monitor history. B adds HMS smoke. Both use the same monitor-days.
- Trained on 2022 to 2024, tested on 2025. Testing on 2023, which has most USG+ days, is only a
  check, since it trains on later years.
- Models: logistic regression, random forest, balanced bagging, AdaBoost, gradient
  boosting, soft voting, and late fusion (stacking), all against persistence (tomorrow = today).
- Tuning holds out one training year at a time and never sees the test year.
- EPA's fire flag and the next day's HMS are left out, since neither is known in advance.

Outputs in `output/task2/`: `metrics.csv`, `integration_gain.csv` (B minus A with 95%
intervals), `confusion.csv`, `importance.csv`, `tuning.csv`, `rows_by_year.csv` and three figures.

`python -m task2.experiments` (about 4 minutes) adds feature groups to set B one at a time
and writes `experiments.csv`. Two groups use data the daily table leaves out: today's
hourly values and monitors in neighboring states (from the EPA zips in `data/raw/`).

Tests: `python -m pytest task2`

## Preliminary Results

Task 1 and Task 2 tables, figures and the demo map from a clean run of the pipeline are saved
in [`results/`](results/README.md).

## Known Limitations

Incomplete components: Task 2 has no PurpleAir feature set (set C), the alignment checks skip the PurpleAir files, and 18 of the 50 hand-checked monitor-days in `results/validation/checked_examples.csv` are marked "disagree" and still need notes on why.

- PurpleAir needs your own key, and the results saved here use only EPA monitors and HMS smoke.
- The sensor correction is checked against monitors up to 1 km away since we didn't find a sensor within 50 m of one.
- The alignment checks don't cover the PurpleAir files yet.
- Task 2 doesn't use PurpleAir (feature set C) since the saved results have no PurpleAir data, and 2025 has only 25 USG+ monitor-days to test on.
- HMS describes smoke in the whole air column and the daily class is the highest one at any time that day, so being under a plume doesn't mean the smoke reached the ground.
- Monitor days use Eastern standard time like EPA's and HMS files are dated in UTC, which line up during the daytime hours HMS is drawn from.
- About half of the monitor hours in the periods we study have no smoke status, so the hourly results leave them out.
- Plumes often cover all of the monitors or none of them, so the overall difference mostly compares smoky days with clear days and the same day comparison only has a few dates to work with.
- Only 38 monitors reported in June 2023 compared to 51 in August 2025.


## Role 3: PurpleAir Sensors & EPA Correction (`purpleair_pipeline.py`)

### Requirements & Setup
- Requires `PURPLEAIR_API_KEY` environment variable (free read key from `develop.purpleair.com`; never commit keys or PurpleAir data files per PurpleAir ToS §4.3).
- Packages: `pandas`, `numpy`, `pyarrow`, `geopandas`, `requests`, `matplotlib`.

### How to Run
```powershell
$env:PURPLEAIR_API_KEY="YOUR_KEY_HERE"
python purpleair_pipeline.py
```

### Why the Check Uses 1 km Instead of 50 m
We planned to check the correction against monitors within 50 m like Barkjohn et al. (2021) did, but we didn't find a Pennsylvania sensor that close to a monitor, so the script compares each sensor with its nearest monitor within 1 km. That's a weaker check since the two can be breathing different air, so some of the leftover error comes from the distance and not the sensor, and the results shouldn't be read as collocated ones. The match table still flags which pairs are within 50 m.

![PurpleAir readings against the nearest EPA monitor before and after correction](figures/purpleair_correction_validation.png)

Data from [PurpleAir](https://www.purpleair.com).


## Role 4: Shared Schema, Integration and Alignment Validation (`schema.py`, `integrate.py`, `validate_alignment.py`)

### Requirements

- Python 3.10+
- `pandas`, `numpy`, `pyarrow` (no other packages)

### How to Run

The full pipeline runs these steps last, after the AQS, smoke and (if a key is set) PurpleAir steps:

```
python3 run_pipeline.py
```

Or run the pieces on their own from the repository folder:

```
python3 schema.py              # check every source file against the schema (OK / FAIL per file)
python3 integrate.py           # build the integrated tables (checks its own output against the schema)
python3 validate_alignment.py  # write the validation report; exits with an error if a check fails
```

PurpleAir files are optional. If `purpleair_*.parquet` is not in `data/processed/`, the integration
report says so and the tables are built from AQS and smoke data only.

### What It Does

1. **Shared schema (`schema.py`).** Defines every source table and the integrated tables: column names,
   types, units, allowed values, and unique keys. Timestamps are UTC hour-start. Daily values use
   `date_local`, the local *standard-time* day (UTC-5, no daylight saving), the same day EPA uses
   for its daily means. Station IDs are `SS-CCC-NNNN-P` for AQS monitors and `PA_<sensor_index>` for
   PurpleAir sensors. All PM2.5 values are in ug/m3. A file that does not conform fails with every
   problem listed.
2. **Integration (`integrate.py`).** Merges AQS monitors, PurpleAir sensors and HMS smoke status into
   `integrated_hourly` and `integrated_daily`. Every rule below is counted in the integration report.
3. **Alignment validation (`validate_alignment.py`).** Checks match coverage, reconciles our daily
   means against EPA's own daily file, runs data quality checks on every file, and draws a seeded
   sample of monitor-days for hand-checking against the smoke plots.

### Integration Rules

| Problem | Rule |
|---|---|
| Duplicates | Exact repeats of a station-hour or station-day are dropped (last kept). Smoke rows repeated across HMS windows are dropped (first kept). Several instruments at one AQS site are resolved earlier by `aqs_pipeline.py` (one POC per time span, logged in `poc_selection_log.csv`). |
| Conflicts | The monitor wins. A PurpleAir sensor within 50 m of a monitor is dropped in hours where the monitor has a valid reading, and kept (tagged `PurpleAir_corrected`) where the monitor is missing. Sensors that are not collocated are separate places, so both rows stay, tagged by source. |
| Missing values | Never imputed. `pm25_final` stays null and `pm25_origin` is `missing`. |
| Units | Everything in ug/m3. PurpleAir `pm25_final` is the corrected value; the uncorrected reading is kept in `pm25_raw`. |
| Smoke status | `inside_main` (Medium or Heavy), `light_only`, `outside`, `unknown` (an hour outside every timed polygon) or `not_assessed` (outside the HMS date windows). `unknown` and `not_assessed` are not the same as "no smoke". |

### Outputs

- `data/processed/integrated_hourly.parquet`: one row per station-hour, with `pm25_final`, `pm25_origin`,
  `pm25_raw`, `smoke_status`, `density`.
- `data/processed/integrated_daily.parquet`: one row per station-day, with the same fields plus
  `aqi_category` and `hours_with_main`.
- `output/integration/integration_report.md`: a count for every rule applied.
- `output/validation/alignment_report.md`: data quality checks, match coverage, and the EPA reconciliation.
- `output/validation/reconciliation_diffs.csv`: every station-day where our daily mean differs from EPA's by more than 0.5 ug/m3.
- `output/validation/checked_examples.csv`: the sample of monitor-days to hand-check (`manual_check` and `notes` are filled in by hand).

### Known Limitations

- Smoke status exists only for the HMS date windows. All other rows are `not_assessed`, so analyses
  that use smoke status must filter them out.
- About half of the hourly smoke rows inside the windows are `unknown`: HMS polygons are timed to
  satellite passes, so many hours have no polygon coverage either way. The daily table is the safer
  basis for inside/outside comparisons.
- `aqs_pipeline.py` removes negative hourly readings, while EPA's daily means appear to include them.
  This explains the largest reconciliation difference we traced (one Allegheny County monitor-day) and
  may affect other days; the list of days is in `reconciliation_diffs.csv`.
- Readings removed upstream appear as absent hours, not null rows, so `pm25_origin = missing` does not
  measure coverage.
- PurpleAir data needs an API key and is not redistributed in the repository. Without it, sensors are
  left out. The PurpleAir pipeline reports no sensor within 50 m of an AQS monitor in this sample, so
  the monitor-wins rule has nothing to resolve on the real data and sensor validation uses a 1 km
  neighborhood.



### Generative AI Use Note
Generative AI was used to assist with Python troubleshooting, code review, and documentation. All suggestions were reviewed and adjusted to meet project requirements, with final implementation and validation handled by the project team.

