# Preliminary Results

These come from a full rerun of `run_pipeline.py` on December 5 at commit `1b37ca1`,
using only public EPA and NOAA data. There's no PurpleAir data in this folder. Monitor
days use Eastern standard time (UTC-5) all year, the same way EPA counts them.

## Task 1: daily PM2.5 inside vs outside Medium and Heavy smoke

Medians are in µg/m³ and the interval comes from resampling whole dates.

| Period | Inside | Outside | Difference (95% interval) | Monitor days inside / outside |
|---|---|---|---|---|
| June 2023 | 22.7 | 10.0 | 12.7 (4.3 to 22.5) | 674 / 421 |
| August 2025 | 21.8 | 5.9 | 15.9 (10.6 to 19.8) | 197 / 1,341 |
| April 2024 (comparison) | none | 5.4 | n/a | 0 / 1,378 |

Comparing monitors on the same day gives a smaller difference, 8.2 over 7 days in June
2023 and 5.0 over 4 days in August 2025, so a lot of the gap above is smoky days
against clear days.

Combining the sources matters since almost every monitor day above 35.4 µg/m³ was
under a Medium or Heavy plume, 187 of 190 in June 2023 and all 18 in August 2025,
but most days under a plume stayed at or below that level, 72% and 91%.

## Files in `task1/`

- `summary_daily.csv` and `summary_hourly.csv` have the full comparison for each period.
- `by_density.csv` splits PM2.5 by HMS smoke class.
- `integration_value.csv` counts where the plume status and the ground reading disagree.
- `pm25_inside_vs_outside.png`, `timeline_june_2023.png` and `timeline_august_2025.png` are the figures.
- `demo_map.html` is the interactive map, download it and open it in a browser with internet. June 8, 2023 shows the contrast well.
