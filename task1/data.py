"""Load monitor readings with their smoke exposure.

Task 1 and the demo map read data only through this module. It joins the Role 1
(AQS) and Role 2 (HMS) outputs directly; when the shared merged table exists,
change these two loaders and nothing else.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SMOKE_COLUMNS = ["density", "smoke_main", "smoke_incl_light", "data_status"]


def _smoke(path: Path, time_col: str, source: str = "AQS") -> pd.DataFrame:
    smoke = pd.read_parquet(path)
    smoke = smoke[smoke["source"] == source]
    return smoke[["station_id", time_col, *SMOKE_COLUMNS]]


def join_daily(aqs: pd.DataFrame, smoke: pd.DataFrame) -> pd.DataFrame:
    """One row per monitor and local day.

    AQS days are Eastern standard time (UTC-5) dates, as EPA's are, and HMS files
    are dated in UTC. HMS is drawn from daytime imagery, when the two dates agree
    in Pennsylvania.
    Monitor-days outside the HMS date windows keep a null smoke status.
    """
    aqs = aqs.assign(date=pd.to_datetime(aqs["date_local"]).astype("datetime64[ns]"))
    smoke = smoke.assign(date=smoke["date"].astype("datetime64[ns]"))
    out = aqs.merge(smoke, on=["station_id", "date"], how="left", validate="one_to_one")
    out["data_status"] = out["data_status"].fillna("outside_hms_windows")
    return out.drop(columns="date_local")


def join_hourly(aqs: pd.DataFrame, smoke: pd.DataFrame) -> pd.DataFrame:
    """One row per monitor and UTC hour, with the local date attached."""
    aqs = aqs.assign(hour_utc=aqs["time_utc"].astype("datetime64[ns, UTC]"),
                     date=pd.to_datetime(aqs["date_local"]).astype("datetime64[ns]"))
    smoke = smoke.assign(hour_utc=smoke["hour_utc"].astype("datetime64[ns, UTC]"))
    out = aqs.merge(smoke, on=["station_id", "hour_utc"], how="left", validate="one_to_one")
    out["data_status"] = out["data_status"].fillna("outside_hms_windows")
    return out.drop(columns=["date_local", "time_utc"])


def load_daily(processed) -> pd.DataFrame:
    processed = Path(processed)
    return join_daily(pd.read_parquet(processed / "aqs_daily.parquet"),
                      _smoke(processed / "smoke_exposure.parquet", "date"))


def load_hourly(processed) -> pd.DataFrame:
    processed = Path(processed)
    return join_hourly(pd.read_parquet(processed / "aqs_hourly.parquet"),
                       _smoke(processed / "smoke_exposure_hourly.parquet", "hour_utc"))


def load_sensor_daily(processed) -> pd.DataFrame:
    """One row per PurpleAir sensor and local day, with the corrected PM2.5 as
    pm25_ugm3. Needs the Role 3 outputs and the smoke join run on the sensors.
    """
    processed = Path(processed)
    daily = pd.read_parquet(processed / "purpleair_daily.parquet")
    daily = daily.rename(columns={"pm25_ugm3": "pm25_raw_ugm3",
                                  "pm25_corrected": "pm25_ugm3"})
    return join_daily(daily, _smoke(processed / "purpleair_smoke" / "smoke_exposure.parquet",
                                    "date", "PurpleAir"))


def load_stations(processed) -> pd.DataFrame:
    return pd.read_parquet(Path(processed) / "stations.parquet")
