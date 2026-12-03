# Preliminary Results

These come from a clean run of `run_pipeline.py` on December 3 at commit `ebf34f0`,
using only public EPA and NOAA data. There's no PurpleAir data in this folder.

## Task 1: daily PM2.5 inside vs outside Medium and Heavy smoke

Medians are in µg/m³ and the interval comes from resampling whole dates.

| Period | Inside | Outside | Difference (95% interval) | Monitor days inside / outside |
|---|---|---|---|---|
| June 2023 | 22.7 | 10.0 | 12.7 (3.8 to 22.7) | 673 / 422 |
| August 2025 | 21.8 | 5.9 | 15.9 (11.0 to 19.8) | 197 / 1,339 |
| April 2024 (comparison) | none | 5.3 | n/a | 0 / 1,378 |

Comparing monitors on the same day gives a smaller difference, 8.7 over 7 days in June
2023 and 4.6 over 4 days in August 2025, so a lot of the gap above is smoky days
against clear days.

Combining the sources matters since almost every monitor day above 35.4 µg/m³ was
under a Medium or Heavy plume, 191 of 194 in June 2023 and all 18 in August 2025,
but most days under a plume stayed at or below that level, 72% and 91%.

## Files in `task1/`

- `summary_daily.csv` and `summary_hourly.csv` have the full comparison for each period.
- `by_density.csv` splits PM2.5 by HMS smoke class.
- `integration_value.csv` counts where the plume status and the ground reading disagree.
- `pm25_inside_vs_outside.png`, `timeline_june_2023.png` and `timeline_august_2025.png` are the figures.
- `demo_map.html` is the interactive map, download it and open it in a browser with internet. June 8, 2023 shows the contrast well.
