
#!/usr/bin/env python3
"""
Integration engine (Role 4): merge AQS monitors, PurpleAir sensors and HMS smoke status
into one table that roles 5 and 6 read.
 
    python3 integrate.py                       # run from the data root (repo folder)
    python3 integrate.py --processed data/processed
 
Inputs (data/processed/):  aqs_hourly, aqs_daily, smoke_exposure(_hourly),
    and, when present, purpleair_hourly, purpleair_daily, purpleair_aqs_collocation,
    purpleair_smoke/smoke_exposure(_hourly).
Outputs: integrated_hourly.parquet, integrated_daily.parquet, output/integration/integration_report.md
 
RULES (each one is counted in the report)
  Duplicates   Exact repeats of (station_id, time_utc) or (station_id, date) are dropped, keeping
               the last. Sensors within 50 m of an AQS monitor are the same place: see Conflicts.
               Smoke rows repeated across HMS windows are dropped, keeping the first.
  Conflicts    Monitor wins. If a PurpleAir sensor within 50 m of a monitor has a reading in an
               hour where the monitor also has a valid reading, the sensor row is dropped. Where
               the monitor is missing, the corrected sensor row is kept and tagged. Sensors that
               are not collocated are separate places: both rows stay, tagged by source.
  Missing      Never imputed. pm25_final stays null and pm25_origin = "missing".
  Units        Everything is ug/m3. AQS readings are already ug/m3. PurpleAir pm25_final is the
               Barkjohn-corrected value; the uncorrected cf_1 reading is kept in pm25_raw.
  Smoke        inside_main / light_only / outside come from role 2's flags. Null flags
               (hour outside every timed polygon) are "unknown". Rows outside role 2's date
               windows are "not_assessed". Unknown and not_assessed are NOT "no smoke".
"""
from __future__ import annotations
 
import argparse
import sys
from pathlib import Path
 
import numpy as np
import pandas as pd
 
from schema import validate
 
 
def _read(processed: Path, rel: str):
    p = processed / rel
    return pd.read_parquet(p) if p.exists() else None
 
 
def _day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")
 
 
def smoke_status(main: pd.Series, light: pd.Series) -> pd.Series:
    out = pd.Series("unknown", index=main.index, dtype="object")
    known = main.notna() & light.notna()
    m = main.fillna(False).astype(bool)
    l = light.fillna(False).astype(bool)
    out[known & ~l & ~m] = "outside"
    out[known & l & ~m] = "light_only"
    out[known & m] = "inside_main"
    return out
 
 
def _smoke_frames(processed: Path, daily: bool):
    """Role 2's smoke tables for AQS stations and (if present) PurpleAir sensors."""
    name = "smoke_exposure.parquet" if daily else "smoke_exposure_hourly.parquet"
    parts = [d for d in (_read(processed, name), _read(processed, f"purpleair_smoke/{name}"))
             if d is not None]
    return pd.concat(parts, ignore_index=True) if parts else None
 
 
def _attach_smoke(base: pd.DataFrame, smoke: pd.DataFrame | None, key_cols, log, label):
    cols = ["window", "density", "smoke_main", "smoke_incl_light"] + (
        ["hours_with_main"] if "hours_with_main" in (smoke.columns if smoke is not None else []) else [])
    if smoke is None:
        base["smoke_status"] = "not_assessed"
        base["density"] = pd.Series(pd.NA, index=base.index, dtype="string")
        base["window"] = pd.Series(pd.NA, index=base.index, dtype="string")
        return base
    smoke = smoke[key_cols + cols].copy()
    dups = int(smoke.duplicated(key_cols).sum())
    log.append(f"- {label}: dropped {dups:,} smoke rows repeated across HMS windows (kept first)")
    smoke = smoke.drop_duplicates(key_cols, keep="first")
    m = base.merge(smoke, on=key_cols, how="left", indicator=True)
    status = smoke_status(m["smoke_main"], m["smoke_incl_light"])
    status[m["_merge"] == "left_only"] = "not_assessed"
    m["smoke_status"] = status
    n_in = int((m["_merge"] == "both").sum())
    log.append(f"- {label}: {n_in:,} of {len(m):,} rows fall inside role 2's windows; "
               + ", ".join(f"{k}={v:,}" for k, v in m.smoke_status.value_counts().items()))
    m["density"] = m["density"].astype("string")
    m["window"] = m["window"].astype("string")
    return m.drop(columns=["_merge", "smoke_main", "smoke_incl_light"])
 
 
# ------------------------------------------------------------------ hourly
def build_hourly(processed: Path, log: list):
    aqs = _read(processed, "aqs_hourly.parquet")
    if aqs is None:
        raise SystemExit("aqs_hourly.parquet not found; run aqs_pipeline.py first")
    n0 = len(aqs)
    aqs = aqs.drop_duplicates(["station_id", "time_utc"], keep="last")
    log.append(f"- AQS hourly: {n0:,} rows, {n0 - len(aqs):,} exact duplicates dropped")
    aqs = aqs.assign(pm25_raw=aqs["pm25_ugm3"], pm25_final=aqs["pm25_ugm3"])
    aqs["pm25_origin"] = np.where(aqs.pm25_final.notna(), "AQS", "missing")
    frames = [aqs]
 
    pa = _read(processed, "purpleair_hourly.parquet")
    coll = _read(processed, "purpleair_aqs_collocation.parquet")
    pa_kept = None
    if pa is None:
        log.append("- PurpleAir hourly: file not found, sensors left out of the integrated table")
    else:
        n1 = len(pa)
        pa = pa.drop_duplicates(["station_id", "time_utc"], keep="last")
        log.append(f"- PurpleAir hourly: {n1:,} rows, {n1 - len(pa):,} exact duplicates dropped")
        pa = pa.assign(pm25_raw=pa["pm25_ugm3"], pm25_final=pa["pm25_corrected"])
        pa["pm25_origin"] = np.where(pa.pm25_final.notna(), "PurpleAir_corrected", "missing")
        pa["collocated_aqs_station_id"] = pd.NA
        if coll is not None:
            pairs = coll[coll.is_collocated_50m & coll.aqs_station_id.notna()]
            mapper = dict(zip(pairs.pa_station_id, pairs.aqs_station_id))
            pa["collocated_aqs_station_id"] = pa.station_id.map(mapper)
            log.append(f"- Sensors within 50 m of a monitor: {len(mapper)} of {pa.station_id.nunique()} "
                       f"(within 1 km: {int(coll.is_within_1km.sum())})")
            col_rows = pa[pa.collocated_aqs_station_id.notna()]
            if len(col_rows):
                valid = aqs.loc[aqs.pm25_final.notna(), ["station_id", "time_utc"]].rename(
                    columns={"station_id": "collocated_aqs_station_id"})
                valid["monitor_valid"] = True
                chk = col_rows.merge(valid, on=["collocated_aqs_station_id", "time_utc"], how="left")
                drop_idx = col_rows.index[chk["monitor_valid"].fillna(False).to_numpy()]
                pa = pa.drop(index=drop_idx)
                log.append(f"- Conflicts: {len(drop_idx):,} collocated sensor hours dropped because "
                           f"the monitor had a valid value (monitor wins); {len(col_rows) - len(drop_idx):,} "
                           "kept to fill monitor gaps")
        else:
            log.append("- PurpleAir collocation table not found: no monitor-wins conflicts applied")
        frames.append(pa)
 
    keep = ["station_id", "source", "lat", "lon", "time_utc", "date_local", "pm25_final",
            "pm25_origin", "pm25_raw", "qc_flag", "collocated_aqs_station_id"]
    allh = pd.concat([f.reindex(columns=keep) for f in frames], ignore_index=True)
    # Fallback only: a source without date_local gets the UTC-5 (standard time) date, as EPA uses.
    fallback = (allh["time_utc"] - pd.Timedelta(hours=5)).dt.date
    allh["date_local"] = _day(allh["date_local"].where(allh["date_local"].notna(), fallback))
    allh["collocated_aqs_station_id"] = allh["collocated_aqs_station_id"].astype("string")
    n_missing = int((allh.pm25_origin == "missing").sum())
    log.append(f"- Missing values kept as null and flagged: {n_missing:,} hourly rows with pm25_origin = missing")
 
    smoke = _smoke_frames(processed, daily=False)
    if smoke is not None:
        smoke = smoke.rename(columns={"hour_utc": "time_utc"})
    allh = _attach_smoke(allh, smoke, ["station_id", "time_utc"], log, "Hourly smoke join")
    return allh.sort_values(["station_id", "time_utc"]).reset_index(drop=True)
 
 
# ------------------------------------------------------------------ daily
def build_daily(processed: Path, log: list):
    aqs = _read(processed, "aqs_daily.parquet")
    if aqs is None:
        raise SystemExit("aqs_daily.parquet not found; run aqs_pipeline.py first")
    aqs = aqs.assign(pm25_final=aqs["pm25_ugm3"], pm25_origin="AQS")
    frames = [aqs]
    pa = _read(processed, "purpleair_daily.parquet")
    if pa is not None:
        pa = pa.assign(pm25_final=pa["pm25_corrected"], pm25_origin="PurpleAir_corrected",
                       hours_present=pa["n_valid_hours"], has_fire_flag=pd.NA)
        frames.append(pa)
    else:
        log.append("- PurpleAir daily: file not found, sensors left out")
    keep = ["station_id", "source", "lat", "lon", "date_local", "pm25_final", "pm25_origin",
            "hours_present", "aqi_category", "has_fire_flag"]
    d = pd.concat([f.reindex(columns=keep) for f in frames], ignore_index=True)
    n0 = len(d)
    d["date_local"] = _day(d["date_local"])
    d["has_fire_flag"] = d["has_fire_flag"].astype("boolean")
    d = d.drop_duplicates(["station_id", "date_local"], keep="last")
    log.append(f"- Daily: {n0:,} rows, {n0 - len(d):,} duplicate station-days dropped")
 
    smoke = _smoke_frames(processed, daily=True)
    if smoke is not None:
        smoke = smoke.assign(date_local=_day(smoke["date"]))
        smoke = smoke[smoke["data_status"] == "ok"]
    d = _attach_smoke(d, smoke, ["station_id", "date_local"], log, "Daily smoke join")
    if "hours_with_main" not in d:
        d["hours_with_main"] = pd.array([pd.NA] * len(d), dtype="Int64")
    return d.sort_values(["station_id", "date_local"]).reset_index(drop=True)
 
 
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--report", default="output/integration/integration_report.md")
    args = ap.parse_args(argv)
    processed = Path(args.processed)
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
 
    log: list[str] = []
    hourly = build_hourly(processed, log)
    daily = build_daily(processed, log)
 
    # Fail loudly if our own output breaks the mediated schema
    validate(hourly, "integrated_hourly")
    validate(daily, "integrated_daily")
    hourly.to_parquet(processed / "integrated_hourly.parquet", index=False)
    daily.to_parquet(processed / "integrated_daily.parquet", index=False)
 
    log.append(f"\n- integrated_hourly.parquet: {len(hourly):,} rows, {hourly.station_id.nunique()} stations")
    log.append(f"- integrated_daily.parquet: {len(daily):,} rows, {daily.station_id.nunique()} stations")
    text = "# Integration report\n\n" + "\n".join(log) + "\n"
    report.write_text(text, encoding="utf-8")
    print(text)
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())