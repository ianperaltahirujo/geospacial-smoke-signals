"""Attribute cleaning and exposure aggregation for NOAA HMS smoke polygons.

Pure pandas (no geopandas) so the classification rules can be tested on their own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 0 is reserved for "a polygon is there but its density is unreadable".
DENSITY_RANK = {"Unknown": 0, "Light": 1, "Medium": 2, "Heavy": 3}
RANK_NAME = {v: k for k, v in DENSITY_RANK.items()}
MAIN_MIN_RANK = DENSITY_RANK["Medium"]
LIGHT_MIN_RANK = DENSITY_RANK["Light"]

_DENSITY_ALIASES = {
    "light": "Light", "medium": "Medium", "heavy": "Heavy",
    # Older files coded density as numbers (NOAA pages list the top code as 21 or 27).
    "5": "Light", "16": "Medium", "21": "Heavy", "27": "Heavy",
}


def normalize_density(values: pd.Series) -> pd.Series:
    """Map raw Density values to Light / Medium / Heavy / Unknown."""
    text = values.astype("string").str.strip().str.lower()
    text = text.str.replace(r"\.0+$", "", regex=True)  # "5.000" -> "5"
    return text.map(_DENSITY_ALIASES).fillna("Unknown").astype(object)


def parse_hms_time(values: pd.Series) -> pd.Series:
    """Parse HMS 'YYYYDDD HHMM' (day of year, UTC). Unparseable values become NaT."""
    text = values.astype("string").str.strip()
    parts = text.str.extract(r"^(\d{7})\s+(\d{1,4})$")
    joined = parts[0] + " " + parts[1].str.zfill(4)
    parsed = pd.to_datetime(joined, format="%Y%j %H%M", utc=True, errors="coerce")
    # Reject day 366 in a non-leap year, which some parsers roll into the next year.
    same_year = parsed.dt.year.astype("Int64").astype("string") == parts[0].str[:4]
    return parsed.where(same_year.fillna(False).astype(bool)).astype("datetime64[ns, UTC]")


def clean_attributes(raw: pd.DataFrame, file_date) -> pd.DataFrame:
    """Add date, poly_id, UTC times and density class to one day's polygon table."""
    df = raw.copy()
    day = pd.Timestamp(file_date).normalize()
    df["date"] = pd.Series(day, index=df.index, dtype="datetime64[ns]")
    df["poly_id"] = pd.Series([f"{day:%Y%m%d}_{i:04d}" for i in range(len(df))],
                              index=df.index, dtype=object)
    df["satellite"] = df["Satellite"].astype("string").str.strip()
    df["start_utc"] = parse_hms_time(df["Start"])
    df["end_utc"] = parse_hms_time(df["End"])
    # End before Start is treated as bad data rather than silently repaired.
    df["time_ok"] = (
        df["start_utc"].notna() & df["end_utc"].notna() & (df["end_utc"] >= df["start_utc"])
    )
    df["density"] = normalize_density(df["Density"])
    df["density_rank"] = df["density"].map(DENSITY_RANK).astype("int64")
    return df


def polygon_hours(polys: pd.DataFrame) -> pd.DataFrame:
    """One row per (poly_id, UTC clock hour) that the polygon's time window touches.

    1200-1500 covers hours 12, 13, 14. A zero-length window covers its own hour.
    """
    good = polys.loc[polys["time_ok"], ["poly_id", "start_utc", "end_utc"]]
    ids, hours = [], []
    for pid, start, end in good.itertuples(index=False):
        first = start.floor("h")
        last = (end - pd.Timedelta(1, "ns")).floor("h") if end > start else first
        span = pd.date_range(first, last, freq="h")
        ids.extend([pid] * len(span))
        hours.extend(span)
    return pd.DataFrame({
        "poly_id": pd.Series(ids, dtype=object),
        "hour_utc": pd.Series(pd.to_datetime(hours, utc=True)).astype("datetime64[ns, UTC]"),
    })


def _summarize(matches: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Highest density and overlap information for each group of covering polygons."""
    m = matches.assign(
        is_unknown=matches["density_rank"] == 0,
        known_rank=matches["density_rank"].where(matches["density_rank"] > 0),
    )
    return (
        m.groupby(keys, sort=False)
        .agg(
            n_polygons=("poly_id", "nunique"),
            max_rank=("density_rank", "max"),
            n_classes=("known_rank", "nunique"),
            has_unknown_density=("is_unknown", "max"),
        )
        .reset_index()
    )


def _classify(df: pd.DataFrame, file_ok: pd.Series) -> pd.DataFrame:
    """Turn the summary columns into density and smoke flags.

    NA means "cannot tell" (no data). "None" means data exists and no polygon covers
    the station. The two must never be merged.
    """
    covered = df["n_polygons"].fillna(0) > 0
    known = covered | file_ok
    unknown = df["has_unknown_density"].astype("boolean").fillna(False).astype(bool)
    rank = df["max_rank"].fillna(-1).astype(int)

    density = pd.Series(pd.NA, index=df.index, dtype="string")
    density[known] = "None"
    density[covered] = rank[covered].map(RANK_NAME)
    df["density"] = density

    for col, threshold in (("smoke_main", MAIN_MIN_RANK), ("smoke_incl_light", LIGHT_MIN_RANK)):
        flag = pd.Series(rank >= threshold, index=df.index, dtype="boolean")
        # An unreadable density could be above the threshold, so don't call it False.
        flag[unknown & (rank < threshold)] = pd.NA
        flag[~known] = pd.NA
        df[col] = flag

    df["overlap_flag"] = pd.Series(df["n_polygons"].fillna(0) > 1, dtype="boolean").where(known)
    df["mixed_density"] = pd.Series(df["n_classes"].fillna(0) > 1, dtype="boolean").where(known)
    df["n_polygons"] = df["n_polygons"].fillna(0).astype("Int64").where(known)
    df["has_unknown_density"] = unknown
    return df.drop(columns=["max_rank", "n_classes"])


def _grid(stations: pd.DataFrame, column: str, values) -> pd.DataFrame:
    return stations.merge(pd.DataFrame({column: values}), how="cross")


def build_daily(stations: pd.DataFrame, dates, file_status: dict,
                pairs: pd.DataFrame, polys: pd.DataFrame) -> pd.DataFrame:
    """One row per station and HMS file date.

    stations: station_key, source, station_id, latitude, longitude
    file_status: {Timestamp: "ok" | "no_polygons" | "missing" | ...}
    pairs: station_key, poly_id (station lies inside or on the edge of the polygon)
    polys: output of clean_attributes for every loaded day
    """
    days = pd.Series(pd.to_datetime(list(dates))).astype("datetime64[ns]")
    grid = _grid(stations, "date", days)
    matches = pairs.merge(
        polys[["poly_id", "date", "density_rank", "start_utc", "end_utc", "time_ok"]],
        on="poly_id", how="inner",
    )
    keys = ["station_key", "date"]
    out = grid.merge(_summarize(matches, keys), on=keys, how="left")

    timed = matches[matches["time_ok"]]
    window = (
        timed.groupby(keys, sort=False)
        .agg(first_start_utc=("start_utc", "min"), last_end_utc=("end_utc", "max"))
        .reset_index()
    )
    out = out.merge(window, on=keys, how="left")

    hours = timed.merge(polygon_hours(polys), on="poly_id", how="inner")
    for col, subset in (("hours_with_polygon", hours),
                        ("hours_with_main", hours[hours["density_rank"] >= MAIN_MIN_RANK])):
        counts = subset.groupby(keys, sort=False)["hour_utc"].nunique().rename(col).reset_index()
        out = out.merge(counts, on=keys, how="left")

    untimed = matches.loc[~matches["time_ok"], keys].drop_duplicates().assign(untimed_polygon=True)
    out = out.merge(untimed, on=keys, how="left")
    out["untimed_polygon"] = out["untimed_polygon"].astype("boolean").fillna(False).astype(bool)

    out["data_status"] = out["date"].map(file_status).fillna("not_downloaded")
    file_ok = out["data_status"].isin(["ok", "no_polygons"])
    for col in ("hours_with_polygon", "hours_with_main"):
        out[col] = out[col].fillna(0).astype("Int64").where(file_ok)
    return _classify(out, file_ok)


def build_hourly(stations: pd.DataFrame, dates, file_status: dict,
                 pairs: pd.DataFrame, polys: pd.DataFrame) -> pd.DataFrame:
    """One row per station and UTC hour. `polys` should include one day of padding.

    HMS is drawn from daytime visible imagery. An hour with no polygon anywhere is
    reported as unknown (NA), not as smoke-free.
    """
    days = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    all_hours = [h for d in days for h in pd.date_range(d, periods=24, freq="h", tz="UTC")]
    hour_col = pd.Series(all_hours).astype("datetime64[ns, UTC]")
    grid = _grid(stations, "hour_utc", hour_col)

    ph = polygon_hours(polys)
    matches = pairs.merge(ph, on="poly_id", how="inner").merge(
        polys[["poly_id", "density_rank"]], on="poly_id", how="left"
    )
    keys = ["station_key", "hour_utc"]
    out = grid.merge(_summarize(matches, keys), on=keys, how="left")

    out["date_utc"] = out["hour_utc"].dt.tz_localize(None).dt.normalize()
    status = out["date_utc"].map(file_status).fillna("not_downloaded")
    file_ok = status.isin(["ok", "no_polygons"])
    analyzed = out["hour_utc"].isin(ph["hour_utc"])

    out["data_status"] = "no_polygons_this_hour"
    out.loc[~file_ok, "data_status"] = "file_unavailable"
    out.loc[analyzed & file_ok, "data_status"] = "analyzed"
    covered = out["n_polygons"].fillna(0) > 0
    out.loc[covered, "data_status"] = "analyzed"
    out = _classify(out, analyzed & file_ok)

    # A covering polygon with unreadable times could apply to any hour of its day.
    bad = pairs.merge(polys.loc[~polys["time_ok"], ["poly_id", "date"]], on="poly_id")
    bad = bad[["station_key", "date"]].drop_duplicates().rename(columns={"date": "date_utc"})
    out = out.merge(bad.assign(untimed_polygon=True), on=["station_key", "date_utc"], how="left")
    out["untimed_polygon"] = out["untimed_polygon"].astype("boolean").fillna(False).astype(bool)
    for col in ("smoke_main", "smoke_incl_light"):
        unsure = out["untimed_polygon"] & ~out[col].fillna(False).astype(bool)
        out.loc[unsure, col] = pd.NA
    return out


def empty_pairs() -> pd.DataFrame:
    return pd.DataFrame({
        "station_key": np.array([], dtype="int64"),
        "poly_id": pd.Series([], dtype=object),
    })
