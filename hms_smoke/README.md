# HMS smoke data and spatial join (Role 2)

## Setup

    python -m venv .venv && source .venv\Scripts\activate
    pip install -r requirements.txt
    pytest -q

## First task: one day over Pennsylvania

    python hms_smoke.py plot-day --date 2023-06-28

Downloads the HMS zip and the Census state outlines, prints the file profile and saves `output/smoke_PA_20230628.png`. Add `--hour 15` (UTC) or `--stations monitors.csv --labels`.

## Full run

    python hms_smoke.py download                     # add --task task2 for 2022-2025
    python hms_smoke.py profile                      # output/hms_profile.csv, size summary
    python hms_smoke.py join --stations monitors.csv sensors.csv

Two tasks are built in:

| task | days | covers |
|---|---|---|
| `task1` (default) | 155 | June 2023 (62), Aug 2025 (63), April 2024 as the quiet comparison (30) |
| `task2` | 1,461 | every day 2022 to 2025, about 31 MB of zips |

    python hms_smoke.py profile --task task2
    python hms_smoke.py join --task task2 --no-hourly --stations monitors.csv

Use `--no-hourly` for Task 2 unless you need hours, it skips the large hourly table.
Custom ranges: `--window y2023` or `--window name=2024-10-01:2024-10-31`.

Station files (CSV or parquet) need an id, latitude and longitude in degrees. An optional `source` column labels the network; otherwise the file name is used. Join other tables on `source` + `station_id`.

## Outputs

`smoke_exposure.parquet` has one row per station and HMS file date.
`smoke_exposure_hourly.parquet` has one row per station and UTC hour.

| column | meaning |
|---|---|
| `density` | highest class covering the station: Heavy, Medium, Light, Unknown, `None` (no polygon), null (no data) |
| `smoke_main` | Medium or Heavy (main analysis); null = cannot tell |
| `smoke_incl_light` | Light, Medium or Heavy (sensitivity check) |
| `overlap_flag`, `n_polygons`, `mixed_density` | more than one polygon / count / more than one class |
| `data_status` | daily: ok, no_polygons, missing, read_error, ... ; hourly: analyzed, no_polygons_this_hour, file_unavailable |
| `hours_with_polygon`, `hours_with_main` | daily only: distinct clock hours touched |
| `first_start_utc`, `last_end_utc` | daily only |
| `main_edge_km`, `any_edge_km` | distance to the merged smoke outline; negative = inside |
| `near_main_edge`, `near_any_edge` | within 5 km of that outline (`--edge-km`) |
| `untimed_polygon` | a covering polygon had unreadable or reversed times |

## Rules and limits

- A null doesn't mean "no smoke". Filter on `smoke_main.notna()` before comparing groups.
- HMS is analyst-drawn from daytime imagery. Hours with no polygon anywhere are null. An hourly `None` means other plumes were drawn that hour, not that the station was confirmed clear.
- HMS describes smoke seen in the atmospheric column, not necessarily at ground level.
- `date` is the HMS file date; `hour_utc` is UTC. Convert monitor and sensor timestamps before joining (daily monitor values usually use local standard time).
- Daily density is the highest at any time that day, even if only for part of it. Use the hour counts to apply a minimum-duration rule.
- A station on a polygon edge counts as inside.
- A polygon applies to every clock hour its Start-End window touches.
- Containment and distance use EPSG:5070.
- HMS shows where smoke was in the air column, not whether it reached the ground, and many hours have no polygon at all (daytime imagery only), so those hours are null, not clear.
- The 5 km edge threshold is a placeholder. April 2024 is meant to be quiet; confirm with pa_polygons_main` in the profile (days with Medium/Heavy over Pennsylvania, by window).

## Potential plotting helper

    from hms_smoke import load_stations, plot_day
    st = load_stations(["monitors.csv"])
    fig, ax = plot_day("2023-06-28", stations=st, hour_utc=15, label_stations=True)
    fig.savefig("check.png", dpi=160, bbox_inches="tight")

It returns a Matplotlib figure, so a demo app can display it directly.
