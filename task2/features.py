"""Task 2 rows: one per monitor-day, features known by the end of day t, target = class on t+1.

Smoke comes from a smoke join over every day of 2022 to 2025. The shared join covers
only the Task 1 windows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["Good", "Moderate", "USG+"]  # USG+ = Unhealthy for Sensitive Groups or worse
DENSITY_RANK = {"None": 0, "Light": 1, "Medium": 2, "Heavy": 3}
EDGE_CAP_KM = 500.0  # no plume that day, or one farther than this, counts as this far

MONITOR_FEATURES = [
    "pm25_today", "pm25_lag1", "pm25_lag2", "pm25_mean3", "pm25_mean7", "pm25_change",
    "class_today", "state_mean_today", "state_max_today", "doy_sin", "doy_cos",
]
SMOKE_FEATURES = [
    "density_today", "density_lag1", "hours_with_main", "main_edge_km", "any_edge_km",
    "state_share_main_today",
]
FEATURE_SETS = {
    "A_monitors": MONITOR_FEATURES,
    "B_monitors_hms": MONITOR_FEATURES + SMOKE_FEATURES,
}


def to_class(category: pd.Series) -> pd.Series:
    """EPA AQI category -> 0 Good, 1 Moderate, 2 USG or worse."""
    cls = category.map({"Good": 0, "Moderate": 1})
    return cls.where(cls.notna() | category.isna(), 2).astype("Int64")


def load(processed, smoke_dir) -> pd.DataFrame:
    d = pd.read_parquet(Path(processed) / "integrated_daily.parquet")
    d = d.loc[d["source"] == "AQS", ["station_id", "date_local", "pm25_final", "aqi_category"]]
    smoke = pd.read_parquet(Path(smoke_dir) / "smoke_exposure.parquet")
    smoke = smoke[(smoke["source"] == "AQS") & (smoke["data_status"] == "ok")]
    smoke = smoke.assign(date_local=pd.to_datetime(smoke["date"]).dt.strftime("%Y-%m-%d"))
    smoke = smoke.drop_duplicates(["station_id", "date_local"])[
        ["station_id", "date_local", "density", "hours_with_main", "main_edge_km", "any_edge_km"]]
    d = d.assign(date_local=pd.to_datetime(d["date_local"]).dt.strftime("%Y-%m-%d"))
    out = d.merge(smoke, on=["station_id", "date_local"], how="left", validate="one_to_one")
    out["date"] = pd.to_datetime(out["date_local"])
    return out.drop(columns="date_local").rename(columns={"pm25_final": "pm25"})


def _shift(d: pd.DataFrame, col: str, days: int) -> pd.Series:
    """`col` at the same station `days` calendar days earlier (negative = later).
    A missing day gives NaN. It never takes an older row's value."""
    src = d[["station_id", "date", col]].assign(date=d["date"] + pd.Timedelta(days=days))
    return d[["station_id", "date"]].merge(src, on=["station_id", "date"], how="left")[col].to_numpy()


def build(d: pd.DataFrame) -> pd.DataFrame:
    """Features for day t and the target class for day t+1."""
    d = d.sort_values(["station_id", "date"]).reset_index(drop=True)
    d["cls"] = to_class(d["aqi_category"])
    d["pm25_today"] = d["pm25"]
    d["pm25_lag1"] = _shift(d, "pm25", 1)
    d["pm25_lag2"] = _shift(d, "pm25", 2)
    d["pm25_mean3"] = d[["pm25_today", "pm25_lag1", "pm25_lag2"]].mean(axis=1)
    d["pm25_mean7"] = (d.set_index("date").groupby("station_id")["pm25"]
                       .rolling("7D").mean().to_numpy())
    d["pm25_change"] = d["pm25_today"] - d["pm25_lag1"]
    d["class_today"] = d["cls"].astype(float)
    by_day = d.groupby("date")["pm25"]
    d["state_mean_today"] = by_day.transform("mean")
    d["state_max_today"] = by_day.transform("max")
    doy = d["date"].dt.day_of_year
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)

    d["density_today"] = d["density"].astype("object").map(DENSITY_RANK).astype(float)
    d["density_lag1"] = _shift(d, "density_today", 1)
    d["hours_with_main"] = d["hours_with_main"].astype(float)
    known = d["density_today"].notna()
    for col in ("main_edge_km", "any_edge_km"):
        # NaN on a day with smoke data means no plume of that kind that day.
        d[col] = d[col].astype(float).clip(-EDGE_CAP_KM, EDGE_CAP_KM).where(
            ~known | d[col].notna(), EDGE_CAP_KM)
    d["state_share_main_today"] = (d["density_today"] >= 2).astype(float).where(known).groupby(
        d["date"]).transform("mean")

    d["target"] = pd.array(_shift(d, "cls", -1), dtype="Int64")
    return d[d["target"].notna() & d["pm25_today"].notna()].reset_index(drop=True)


def comparable(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows with smoke status, so A and B are scored on the same rows."""
    return rows[rows["density_today"].notna()].reset_index(drop=True)
