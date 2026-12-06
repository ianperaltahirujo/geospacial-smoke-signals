"""
Shared schema for Smoke Signals (DS 320). Owner: Role 4.

Conventions
-----------
- Timestamps are UTC, hour start, timezone-aware.
- PM2.5 is in ug/m3.
- station_id: AQS monitor  -> "SS-CCC-NNNN-P"  (state-county-site-POC, e.g. 42-001-0001-7)
              PurpleAir    -> "PA_<sensor_index>"  (source label "PurpleAir")
- Extra columns are allowed (reported as warnings); missing required columns fail.

Usage
-----
    from schema import validate
    validate(df, "observations")          # raises SchemaError listing every problem

    python3 schema.py                     # validates every file in data/processed/
"""
import re
import sys
from pathlib import Path

import pandas as pd

SOURCES = {"AQS", "PurpleAir", "OpenAQ"}
AQI_CATEGORIES = {
    "Good", "Moderate", "Unhealthy for Sensitive Groups",
    "Unhealthy", "Very Unhealthy", "Hazardous",
}
DENSITY_CLASSES = {"None", "Light", "Medium", "Heavy"}
PM25_ORIGINS = {"AQS", "PurpleAir_corrected", "missing"}
SMOKE_STATUSES = {"inside_main", "light_only", "outside", "unknown", "not_assessed"}
STATION_ID_RE = re.compile(r"^(\d{2}-\d{3}-\d{4}-\d+|PA_\d+)$")


class SchemaError(ValueError):
    pass


def col(kind, nullable=False, allowed=None, lo=None, hi=None, regex=None, optional=False):
    """optional=True: the column may be absent from a source file (reported as a note)."""
    return dict(kind=kind, nullable=nullable, allowed=allowed, lo=lo, hi=hi, regex=regex,
                optional=optional)


# kind: str | float | int | bool | datetime_utc | date
TABLES = {
    # One row per station (AQS monitor or PurpleAir sensor).
    "stations": dict(
        key=["station_id"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "site_id": col("str", nullable=True),          # AQS site (no POC); null for sensors
            "source": col("str", allowed=SOURCES),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "datum": col("str", nullable=True),
            "state_name": col("str", nullable=True),
            "county_name": col("str", nullable=True, optional=True),   # AQS only
            "poc": col("str", nullable=True, optional=True),           # AQS only
            "first_utc": col("datetime_utc", nullable=True),
            "last_utc": col("datetime_utc", nullable=True),
            "n_hours": col("int", nullable=True, lo=0),
        },
    ),
    # Hourly PM2.5 observations from any source, one row per station-hour.
    "observations": dict(
        key=["station_id", "time_utc"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "source": col("str", allowed=SOURCES),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "time_utc": col("datetime_utc"),
            "pm25_ugm3": col("float", nullable=True, lo=0, hi=2000),       # raw reading
            "pm25_corrected": col("float", nullable=True, lo=0, hi=2000),  # = raw for AQS; EPA-corrected for PurpleAir
            "qc_flag": col("str", nullable=True),
        },
    ),
    # Daily PM2.5 + AQI category, one row per station-day (local date).
    "daily": dict(
        key=["station_id", "date_local"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "source": col("str", allowed=SOURCES),
            "date_local": col("date"),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "pm25_ugm3": col("float", lo=0, hi=2000),
            "hours_present": col("int", lo=0, hi=25),   # 25 = DST fall-back day
            "has_fire_flag": col("bool"),
            "completeness_ok": col("bool"),
            "pm25_corrected": col("float", nullable=True, lo=0, hi=2000),
            "aqi_category": col("str", allowed=AQI_CATEGORIES),
        },
    ),
    # Role 3 output: one row per sensor-day (clock days must match AQS: UTC-5 standard time).
    "purpleair_daily": dict(
        key=["station_id", "date_local"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "site_id": col("str", nullable=True),
            "source": col("str", allowed=SOURCES),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "date_local": col("date"),
            "pm25_ugm3": col("float", lo=0, hi=2000),          # raw cf_1 daily mean
            "pm25_corrected": col("float", lo=0, hi=2000),     # Barkjohn-corrected daily mean
            "n_valid_hours": col("int", lo=0, hi=25),
            "aqi_category": col("str", nullable=True, allowed=AQI_CATEGORIES),
        },
    ),
    # Role 3 sensor-to-monitor match table.
    "collocation": dict(
        key=["pa_station_id"],
        columns={
            "pa_station_id": col("str", regex=STATION_ID_RE),
            "aqs_station_id": col("str", nullable=True),
            "aqs_site_id": col("str", nullable=True),
            "county_name": col("str", nullable=True),
            "distance_m": col("float", nullable=True, lo=0),
            "is_collocated_50m": col("bool"),
            "is_within_1km": col("bool"),
        },
    ),
    # ---- Mediated (integrated) schema: what roles 5 and 6 read. Built by integrate.py ----
    # pm25_final: AQS monitor value, or the corrected PurpleAir value; pm25_origin says which.
    # smoke_status: inside_main (Medium/Heavy) | light_only | outside | unknown (no usable
    # polygon timing) | not_assessed (outside role 2's date windows).
    "integrated_hourly": dict(
        key=["station_id", "time_utc"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "source": col("str", allowed=SOURCES),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "time_utc": col("datetime_utc"),
            "date_local": col("date"),
            "pm25_final": col("float", nullable=True, lo=0, hi=2000),
            "pm25_origin": col("str", allowed=PM25_ORIGINS),
            "pm25_raw": col("float", nullable=True, lo=0, hi=2000),
            "qc_flag": col("str", nullable=True),
            "smoke_status": col("str", allowed=SMOKE_STATUSES),
            "density": col("str", nullable=True, allowed=DENSITY_CLASSES),
            "window": col("str", nullable=True),
            "collocated_aqs_station_id": col("str", nullable=True),
        },
    ),
    "integrated_daily": dict(
        key=["station_id", "date_local"],
        columns={
            "station_id": col("str", regex=STATION_ID_RE),
            "source": col("str", allowed=SOURCES),
            "lat": col("float", lo=-90, hi=90),
            "lon": col("float", lo=-180, hi=180),
            "date_local": col("date"),
            "pm25_final": col("float", lo=0, hi=2000),
            "pm25_origin": col("str", allowed=PM25_ORIGINS),
            "hours_present": col("int", lo=0, hi=25),
            "aqi_category": col("str", nullable=True, allowed=AQI_CATEGORIES),
            "has_fire_flag": col("bool", nullable=True),
            "smoke_status": col("str", allowed=SMOKE_STATUSES),
            "density": col("str", nullable=True, allowed=DENSITY_CLASSES),
            "hours_with_main": col("int", nullable=True, lo=0, hi=25),
            "window": col("str", nullable=True),
        },
    ),
    # Role 2 output, one row per station-day per window (hms_smoke.py join).
    # density = highest HMS density that day ("None" = no polygon). smoke_main = Medium/Heavy.
    "smoke_daily": dict(
        key=["window", "station_id", "date"],
        columns={
            "window": col("str"),
            "source": col("str", allowed=SOURCES),
            "station_id": col("str", regex=STATION_ID_RE),
            "latitude": col("float", lo=-90, hi=90),
            "longitude": col("float", lo=-180, hi=180),
            "date": col("date"),
            "n_polygons": col("int", nullable=True, lo=0),
            "has_unknown_density": col("bool"),
            "hours_with_polygon": col("int", nullable=True, lo=0, hi=25),
            "hours_with_main": col("int", nullable=True, lo=0, hi=25),
            "untimed_polygon": col("bool"),
            "data_status": col("str"),
            "density": col("str", nullable=True, allowed=DENSITY_CLASSES),
            "smoke_main": col("bool", nullable=True),
            "smoke_incl_light": col("bool", nullable=True),
            "overlap_flag": col("bool", nullable=True),
            "mixed_density": col("bool", nullable=True),
        },
    ),
    # Role 2 output, one row per station-hour per window. Hours with no timed polygon
    # have data_status "no_polygons_this_hour" and NULL smoke flags (status unknown).
    "smoke_hourly": dict(
        key=["window", "station_id", "hour_utc"],
        columns={
            "window": col("str"),
            "source": col("str", allowed=SOURCES),
            "station_id": col("str", regex=STATION_ID_RE),
            "latitude": col("float", lo=-90, hi=90),
            "longitude": col("float", lo=-180, hi=180),
            "hour_utc": col("datetime_utc"),
            "n_polygons": col("int", nullable=True, lo=0),
            "has_unknown_density": col("bool"),
            "date_utc": col("date"),
            "data_status": col("str"),
            "density": col("str", nullable=True, allowed=DENSITY_CLASSES),
            "smoke_main": col("bool", nullable=True),
            "smoke_incl_light": col("bool", nullable=True),
            "overlap_flag": col("bool", nullable=True),
            "mixed_density": col("bool", nullable=True),
            "untimed_polygon": col("bool"),
        },
    ),
}


def _check_kind(s, kind):
    if kind == "str":
        return pd.api.types.is_string_dtype(s) or s.dtype == object
    if kind == "float":
        return pd.api.types.is_float_dtype(s) or pd.api.types.is_integer_dtype(s)
    if kind == "int":
        return pd.api.types.is_integer_dtype(s)
    if kind == "bool":
        return pd.api.types.is_bool_dtype(s)
    if kind == "datetime_utc":
        return isinstance(s.dtype, pd.DatetimeTZDtype) and str(s.dt.tz) == "UTC"
    if kind == "date":
        return True  # checked by parsing below
    raise ValueError(kind)


def validate(df, table, raise_on_error=True):
    """Check df against TABLES[table]. Returns (errors, warnings); raises SchemaError if errors."""
    spec = TABLES[table]
    errors, warnings = [], []

    missing = [c for c, c_spec in spec["columns"].items()
               if c not in df.columns and not c_spec["optional"]]
    if missing:
        errors.append(f"missing columns: {missing}")
    absent_optional = [c for c, c_spec in spec["columns"].items()
                       if c not in df.columns and c_spec["optional"]]
    if absent_optional:
        warnings.append(f"optional columns absent: {absent_optional}")
    extra = [c for c in df.columns if c not in spec["columns"]]
    if extra:
        warnings.append(f"extra columns (allowed): {extra}")

    for name, c in spec["columns"].items():
        if name not in df.columns:
            continue
        s = df[name]
        nn = s.dropna()
        if not c["nullable"] and s.isna().any():
            errors.append(f"{name}: {int(s.isna().sum())} null values (not allowed)")
        if not _check_kind(s, c["kind"]):
            errors.append(f"{name}: dtype {s.dtype} is not {c['kind']}")
            continue
        if c["kind"] == "date" and len(nn):
            if pd.to_datetime(nn, errors="coerce").isna().any():
                errors.append(f"{name}: unparseable dates")
        if c["kind"] == "datetime_utc" and len(nn):
            bad = ((nn.dt.minute != 0) | (nn.dt.second != 0)).sum()
            if bad:
                errors.append(f"{name}: {int(bad)} timestamps not on the hour")
        if c["lo"] is not None and len(nn) and nn.min() < c["lo"]:
            errors.append(f"{name}: min {nn.min()} < {c['lo']}")
        if c["hi"] is not None and len(nn) and nn.max() > c["hi"]:
            errors.append(f"{name}: max {nn.max()} > {c['hi']}")
        if c["allowed"] is not None and len(nn):
            bad = set(nn.unique()) - c["allowed"]
            if bad:
                errors.append(f"{name}: unexpected values {sorted(map(str, bad))}")
        if c["regex"] is not None and len(nn):
            bad = nn[~nn.astype(str).str.match(c["regex"])]
            if len(bad):
                errors.append(f"{name}: {len(bad)} values with bad format, e.g. {bad.iloc[0]!r}")

    key = [k for k in spec["key"] if k in df.columns]
    if len(key) == len(spec["key"]):
        dups = int(df.duplicated(key).sum())
        if dups:
            errors.append(f"{dups} duplicate rows on key {spec['key']}")

    if errors and raise_on_error:
        raise SchemaError(f"[{table}] " + " | ".join(errors))
    return errors, warnings


# Which processed file maps to which table
FILES = {
    "stations.parquet": "stations",
    "aqs_hourly.parquet": "observations",
    "aqs_daily.parquet": "daily",
    "smoke_exposure.parquet": "smoke_daily",           # role 2
    "smoke_exposure_hourly.parquet": "smoke_hourly",   # role 2
    "purpleair_stations.parquet": "stations",          # role 3
    "purpleair_hourly.parquet": "observations",        # role 3
    "purpleair_daily.parquet": "purpleair_daily",      # role 3
    "purpleair_aqs_collocation.parquet": "collocation",  # role 3
    "integrated_hourly.parquet": "integrated_hourly",  # role 4 (integrate.py)
    "integrated_daily.parquet": "integrated_daily",    # role 4 (integrate.py)
}


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed")
    failed = False
    for fname, table in FILES.items():
        path = folder / fname
        if not path.exists():
            print(f"SKIP  {fname} (not found)")
            continue
        errs, warns = validate(pd.read_parquet(path), table, raise_on_error=False)
        print(f"{'FAIL' if errs else 'OK  '}  {fname} -> {table}")
        for e in errs:
            print(f"      ERROR: {e}")
        for w in warns:
            print(f"      note: {w}")
        failed |= bool(errs)
    sys.exit(1 if failed else 0)