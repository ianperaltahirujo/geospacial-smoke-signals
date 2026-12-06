# Preliminary Results

Task 1 comes from a full rerun of `run_pipeline.py` on December 6 from a fresh clone at
commit `9492da2`, using only public EPA and NOAA data (a rerun gave the same Task 1 tables
and Task 2 numbers to within 0.007). There's no PurpleAir data in this folder. Monitor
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

## Task 2: next-day AQI class (Good, Moderate, USG+)

Same run, plus the all-days smoke join. Tuning never used the test year.

Trained on 2022 to 2024 and tested on 2025 (17,068 monitor-days, 25 USG+):

| Model | Macro-F1, A: monitors | Macro-F1, B: + HMS | USG+ recall, B | USG+ precision, B |
|---|---|---|---|---|
| Persistence (tomorrow = today) | 0.593 | | 0.36 | 0.32 |
| Logistic regression | 0.548 | 0.543 | 0.32 | 0.13 |
| Random forest | 0.539 | 0.516 | 0.40 | 0.05 |
| Balanced bagging | 0.517 | 0.520 | 0.56 | 0.06 |
| AdaBoost | 0.523 | 0.546 | 0.20 | 0.15 |
| Gradient boosting | 0.486 | 0.517 | 0.16 | 0.10 |
| Soft voting | 0.518 | 0.517 | 0.08 | 0.13 |
| Late fusion (stacking) | | 0.485 | 0.00 | 0.00 |

No model beat persistence. Every B minus A interval for macro-F1 included 0, except late
fusion, which was worse. With 25 USG+ days, one day moves USG+ recall by 4 points.

Tested on 2023 (227 USG+, trained on the other three years), persistence scored 0.661 and
the best model, soft voting with B, scored 0.658. HMS gave a small gain there, with the 95%
interval above 0, for soft voting (+0.014, +0.005 to +0.024), the random forest and late fusion.

This is likely because smoke that reaches the ground already shows in today's readings,
so today's plume map adds little about tomorrow.

Adding feature groups with `task2.experiments` (logistic regression with a tuned cutoff, macro-F1):

| Features | 2025 | 2023 |
|---|---|---|
| Persistence | 0.593 | 0.661 |
| B | 0.542 | 0.594 |
| B + today's evening values | 0.573 | 0.653 |
| B + monitors in neighboring states | 0.581 | 0.626 |
| B + evening and neighboring states | 0.603 | 0.686 |

With both groups, the model beat set B in both years, with 95% intervals above 0. It also
scored above persistence, but that gap was within chance. Calendar, longer history and
smoke dynamics changed nothing in either year. USG+ F1 stayed below persistence (0.25 vs
0.34 in 2025). The evening values assume the forecast is made at midnight.

## Files in `task1/`

- `summary_daily.csv` and `summary_hourly.csv` have the full comparison for each period.
- `by_density.csv` splits PM2.5 by HMS smoke class.
- `integration_value.csv` counts where the plume status and the ground reading disagree.
- `pm25_inside_vs_outside.png`, `timeline_june_2023.png` and `timeline_august_2025.png` are the figures.
- `demo_map.html` is the interactive map, download it and open it in a browser with internet. June 8, 2023 shows the contrast well.

## Files in `task2/`

- `metrics.csv` has every model, feature set and test year. `integration_gain.csv` has
  B minus A with intervals from resampling test dates.
- `models_test_2025.png` compares all models. `confusion.csv` and `confusion_test_2025.png`
  are the confusion matrices (logistic regression).
- `tuning.csv` has the hyperparameters picked for each model and their validation macro-F1.
- `importance.csv` and `importance.png` are the permutation importance for logistic regression with set B.
- `rows_by_year.csv` counts monitor-days by next-day class and year.
- `experiments.csv` has every feature group, with 95% intervals against persistence and set B.
