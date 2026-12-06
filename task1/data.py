"""Load monitor readings with their smoke exposure.

Task 1 and the demo map read data only through this module, and this module reads only
the shared tables from integrate.py (integrated_daily and integrated_hourly). A smoke
status that is `unknown` (an hour outside every timed polygon) or `not_assessed` (outside
the HMS date windows) stays null, never "no smoke".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# smoke_status -> flag. Statuses missing here (unknown, not_assessed) give a null flag.
MAIN = {"inside_main": True, "light_only": False, "outside": False}
INCL_LIGHT = {"inside_main": True, "light_only": True, "outside": False}


def add_flags(table: pd.DataFrame) -> pd.DataFrame:
    """smoke_main (Medium or Heavy) and smoke_incl_light (Light counts too) from smoke_status."""
    status = table["smoke_status"]
    return table.assign(smoke_main=status.map(MAIN).astype("boolean"),
                        smoke_incl_light=status.map(INCL_LIGHT).astype("boolean"))


def _integrated(processed, name: str, source: str) -> pd.DataFrame:
    table = pd.read_parquet(Path(processed) / f"{name}.parquet")
    return add_flags(table[table["source"] == source].reset_index(drop=True))


def load_daily(processed) -> pd.DataFrame:
    """One row per monitor and local day (Eastern standard time, as EPA's)."""
    table = _integrated(processed, "integrated_daily", "AQS")
    return table.assign(date=pd.to_datetime(table["date_local"]).astype("datetime64[ns]")).rename(
        columns={"pm25_final": "pm25_ugm3"}).drop(columns="date_local")


def load_hourly(processed) -> pd.DataFrame:
    """One row per monitor and UTC hour, with the local date attached."""
    table = _integrated(processed, "integrated_hourly", "AQS")
    return table.assign(date=pd.to_datetime(table["date_local"]).astype("datetime64[ns]"),
                        hour_utc=table["time_utc"].astype("datetime64[ns, UTC]")).rename(
        columns={"pm25_final": "pm25_ugm3"}).drop(columns=["date_local", "time_utc"])


def load_sensor_daily(processed) -> pd.DataFrame:
    """One row per PurpleAir sensor and local day, with the corrected PM2.5 as pm25_ugm3.
    Needs the PurpleAir steps to have run before integrate.py."""
    table = _integrated(processed, "integrated_daily", "PurpleAir")
    return table.assign(date=pd.to_datetime(table["date_local"]).astype("datetime64[ns]")).rename(
        columns={"pm25_final": "pm25_ugm3"}).drop(columns="date_local")


def load_stations(processed) -> pd.DataFrame:
    return pd.read_parquet(Path(processed) / "stations.parquet")
