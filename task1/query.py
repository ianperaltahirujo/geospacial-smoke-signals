"""Task 1: PM2.5 at monitors inside vs outside Medium/Heavy HMS smoke plumes.

Main definition: "inside" is smoke_main True (Medium or Heavy), "outside" is
smoke_main False (Light only, or no polygon). The sensitivity check swaps in
smoke_incl_light. Rows whose smoke status is null are never counted as clear.

Monitor-days from the same date share weather and smoke, so they are not
independent and the pooled Mann-Whitney p-value overstates the evidence. Two
checks account for that: a bootstrap that resamples whole dates, and a
comparison of inside and outside monitors at the same time (the same date for
daily values, the same UTC hour for hourly values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERIODS = {
    "June 2023": ("2023-06-01", "2023-06-30"),
    "August 2025": ("2025-08-01", "2025-08-31"),
    "April 2024 (comparison)": ("2024-04-01", "2024-04-30"),
}
EVENTS = ["June 2023", "August 2025"]
DEFINITIONS = {"Medium/Heavy": "smoke_main", "Light or worse": "smoke_incl_light"}
DENSITY_ORDER = ["None", "Light", "Medium", "Heavy", "Unknown"]
USG_ABOVE = 35.4  # 24-hour PM2.5 above this is Unhealthy for Sensitive Groups or worse


def in_period(df: pd.DataFrame, name: str) -> pd.DataFrame:
    start, end = PERIODS[name]
    return df[df["date"].between(pd.Timestamp(start), pd.Timestamp(end))]


def _split(df: pd.DataFrame, flag: str):
    known = df[df[flag].notna() & df["pm25_ugm3"].notna()]
    inside = known[flag].astype(bool).to_numpy()
    return known, inside


def compare(df: pd.DataFrame, flag: str) -> dict:
    """Pooled comparison of all monitor-days (or monitor-hours) in `df`."""
    known, inside = _split(df, flag)
    a = known.loc[inside, "pm25_ugm3"].to_numpy()
    b = known.loc[~inside, "pm25_ugm3"].to_numpy()
    out = {
        "n_total": len(df),
        "n_unknown_smoke": len(df) - len(known),
        "n_inside": len(a),
        "n_outside": len(b),
        "median_inside": np.median(a) if len(a) else np.nan,
        "median_outside": np.median(b) if len(b) else np.nan,
        "mean_inside": a.mean() if len(a) else np.nan,
        "mean_outside": b.mean() if len(b) else np.nan,
        "p75_inside": np.percentile(a, 75) if len(a) else np.nan,
        "p75_outside": np.percentile(b, 75) if len(b) else np.nan,
        "median_difference": np.nan,
        "mannwhitney_p": np.nan,
        "cliffs_delta": np.nan,
    }
    if len(a) and len(b):
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        out["median_difference"] = out["median_inside"] - out["median_outside"]
        out["mannwhitney_p"] = p
        # +1: every inside value is above every outside value; 0: no tendency.
        out["cliffs_delta"] = 2 * u / (len(a) * len(b)) - 1
    return out


def bootstrap_by_date(df: pd.DataFrame, flag: str, n_boot: int = 2000, seed: int = 0):
    """95% interval for the median difference, resampling whole dates."""
    known, inside = _split(df, flag)
    values = known["pm25_ugm3"].to_numpy()
    codes, dates = pd.factorize(known["date"])
    if len(dates) < 2:
        return (np.nan, np.nan)
    rows = [np.flatnonzero(codes == i) for i in range(len(dates))]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        take = np.concatenate([rows[i] for i in rng.integers(0, len(dates), len(dates))])
        mask = inside[take]
        if mask.any() and not mask.all():
            diffs.append(np.median(values[take][mask]) - np.median(values[take][~mask]))
    # A sample with only one group has no difference; too many of those means
    # the interval would not be trustworthy.
    if len(diffs) < 0.9 * n_boot:
        return (np.nan, np.nan)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return (low, high)


def same_time(df: pd.DataFrame, flag: str, by: str = "date") -> pd.DataFrame:
    """Median inside minus median outside, for each time that has both groups.

    by: "date" for daily values, "hour_utc" for hourly values.
    """
    known, inside = _split(df, flag)
    known = known.assign(inside=inside)
    med = known.groupby([by, "inside"])["pm25_ugm3"].median().unstack()
    med = med.reindex(columns=[False, True]).dropna()
    return pd.DataFrame({"outside": med[False], "inside": med[True],
                         "difference": med[True] - med[False]})


def same_time_summary(df: pd.DataFrame, flag: str, by: str = "date") -> dict:
    times = same_time(df, flag, by)
    diff = times["difference"].to_numpy()
    dates = (pd.Series(times.index).dt.date.nunique() if len(times) else 0)
    # Hours within a date are strongly related, so only daily pairs get a test.
    p = np.nan
    if by == "date" and len(diff) >= 6 and np.any(diff != 0):
        p = stats.wilcoxon(diff).pvalue
    return {
        "same_time_pairs": len(diff),
        "same_time_dates": dates,
        "same_time_median_difference": np.median(diff) if len(diff) else np.nan,
        "same_time_share_inside_higher": (diff > 0).mean() if len(diff) else np.nan,
        "same_time_wilcoxon_p": p,
    }


def summarize(table: pd.DataFrame, unit: str = "monitor-day",
              by: str = "date") -> pd.DataFrame:
    """One row per period and smoke definition."""
    rows = []
    for period in PERIODS:
        part = in_period(table, period)
        for label, flag in DEFINITIONS.items():
            low, high = bootstrap_by_date(part, flag)
            rows.append({"period": period, "unit": unit, "smoke_definition": label,
                         "monitors": part["station_id"].nunique(),
                         **compare(part, flag),
                         "median_difference_ci_low": low,
                         "median_difference_ci_high": high,
                         **same_time_summary(part, flag, by)})
    return pd.DataFrame(rows)


def by_density(daily: pd.DataFrame) -> pd.DataFrame:
    """PM2.5 for each highest density class covering the monitor that day."""
    rows = []
    for period in PERIODS:
        part = in_period(daily, period)
        part = part[part["density"].notna()]
        for density in DENSITY_ORDER:
            values = part.loc[part["density"] == density, "pm25_ugm3"]
            if values.empty:
                continue
            rows.append({"period": period, "density": density, "n": len(values),
                         "median": values.median(), "p25": values.quantile(0.25),
                         "p75": values.quantile(0.75), "max": values.max(),
                         "share_usg_or_worse": (values > USG_ABOVE).mean()})
    return pd.DataFrame(rows)


def integration_value(daily: pd.DataFrame) -> pd.DataFrame:
    """Where the plume status and the ground reading disagree.

    Smoke overhead with clean ground air is what polygons alone would get wrong.
    Unhealthy ground air with no Medium/Heavy plume is what they would miss.
    """
    rows = []
    for period in PERIODS:
        part = in_period(daily, period)
        part = part[part["smoke_main"].notna()]
        inside = part["smoke_main"].astype(bool)
        high = part["pm25_ugm3"] > USG_ABOVE
        rows.append({
            "period": period,
            "monitor_days": len(part),
            "under_plume": int(inside.sum()),
            "under_plume_and_usg": int((inside & high).sum()),
            "share_of_plume_days_not_usg":
                1 - high[inside].mean() if inside.any() else np.nan,
            "usg_days": int(high.sum()),
            "usg_days_without_plume": int((high & ~inside).sum()),
        })
    return pd.DataFrame(rows)
