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
Generative AI was used in some of the drafting and structuring of `aqs_pipeline.py`.

## Run the Whole Pipeline (`run_pipeline.py`)

```bash
pip install -r requirements.txt
python run_pipeline.py --data-root <folder for data and output>
```

It runs the AQS pipeline, the HMS smoke join, the alignment checks, Task 1 and the
demo map, and skips steps whose outputs already exist (`--force` redoes them). The first run downloads
about 330 MB from EPA and a few MB from NOAA and the Census and took about 18 minutes in our test.
EPA and NOAA data are public so no key or account is needed.

The alignment checks (`validate_alignment.py`) write a report to `output/validation/`
with the schema checks, the match coverage and our daily means against EPA's, and they
stop the pipeline if a quality check fails. `checked_examples.csv` in that folder has
blank columns for hand checks and gets rewritten whenever the checks run again, so
keep a filled in copy somewhere else.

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

Task 1 reads data only through `task1/data.py`, which joins the AQS and HMS
outputs directly until the shared merged table exists.

Tests: `python -m pytest task1`

## Preliminary Results

Task 1 tables, figures and the demo map from a clean run of the pipeline are saved
in [`results/`](results/README.md).

## Known Limitations

- PurpleAir needs your own key, and the results saved here use only EPA monitors and HMS smoke.
- The sensor correction is checked against monitors up to 1 km away since we didn't find a sensor within 50 m of one.
- There's no merged table yet, so Task 1 joins the AQS and HMS outputs directly.
- The alignment checks don't cover the PurpleAir files yet.
- Task 2 isn't in the repo yet.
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
