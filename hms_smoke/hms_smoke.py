from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

import hms_core as core

HMS_URL = ("https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/Smoke_Polygons/"
           "Shapefile/{d:%Y}/{d:%m}/hms_smoke{d:%Y%m%d}.zip")
STATES_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"

# Inclusive date ranges， either edit here or override with --window NAME=START:END.

TASKS = {
    "task1": {
        "june_2023": ("2023-05-15", "2023-07-15"),
        "aug_2025": ("2025-07-15", "2025-09-15"),
        "comparison": ("2024-04-01", "2024-04-30"),
    },
    "task2": {f"y{year}": (f"{year}-01-01", f"{year}-12-31") for year in range(2022, 2026)},
}
WINDOWS = {name: span for task in TASKS.values() for name, span in task.items()}

SOURCE_CRS = "EPSG:4326"
WORK_CRS = "EPSG:5070"  # CONUS Albers, metres
EDGE_KM = 5.0
MAX_SEGMENT_DEG = 0.1  # densify long edges so reprojection keeps their shape
COLORS = {"Unknown": "#9e9e9e", "Light": "#fdd49e", "Medium": "#ef6548", "Heavy": "#7f0000"}


# download

def _fetch(url: str, dest: Path, retries: int = 3) -> tuple[str, str]:
    """Download a zip atomically. Returns (status, detail)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    detail = ""
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return "missing", "HTTP 404"
            r.raise_for_status()
            part.write_bytes(r.content)
            if not zipfile.is_zipfile(part):
                raise ValueError("response is not a zip file")
            part.replace(dest)
            return "downloaded", ""
        except (requests.RequestException, ValueError, OSError) as exc:
            detail = str(exc)
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    part.unlink(missing_ok=True)
    return "download_error", detail


def zip_path(data_dir, day: pd.Timestamp) -> Path:
    return Path(data_dir) / "hms" / f"{day:%Y}" / f"hms_smoke{day:%Y%m%d}.zip"


def download_days(days, data_dir="data", offline=False, force=False) -> dict:
    """Make sure each day's zip is on disk. Returns {day: (status, detail)}."""
    result = {}
    for day in days:
        path = zip_path(data_dir, day)
        if path.exists() and zipfile.is_zipfile(path) and not force:
            result[day] = ("cached", "")
        elif offline:
            result[day] = ("not_downloaded", "offline")
        else:
            result[day] = _fetch(HMS_URL.format(d=day), path)
            if result[day][0] != "downloaded":
                print(f"  {day:%Y-%m-%d}: {result[day][0]} {result[day][1]}", file=sys.stderr)
    return result


# load and clean

def _polygonal(geom):
    """Repair a geometry and keep only its polygon parts."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [p for p in shapely.get_parts(geom)
             if p.geom_type in ("Polygon", "MultiPolygon") and not p.is_empty]
    return shapely.union_all(parts) if parts else None


def read_day(path, day) -> tuple[gpd.GeoDataFrame, dict]:
    """Read one zip. Returns cleaned polygons in WORK_CRS and a profile dict."""
    path = Path(path)
    raw = gpd.read_file(f"zip://{path.resolve()}")
    columns = [c for c in raw.columns if c != raw.geometry.name]
    wanted = {name.lower(): name for name in ("Satellite", "Start", "End", "Density")}
    raw = raw.rename(columns={c: wanted[c.lower()] for c in columns if c.lower() in wanted})
    absent = [name for name in wanted.values() if name not in raw.columns]
    if absent:
        raise ValueError(f"{path.name}: missing field(s) {absent}; found {columns}")

    crs_note = str(raw.crs.to_string()) if raw.crs else f"none (assumed {SOURCE_CRS})"
    if raw.crs is None:
        raw = raw.set_crs(SOURCE_CRS)

    df = core.clean_attributes(raw, day)
    present = df.geometry.notna() & ~df.geometry.is_empty
    n_invalid = int((~df.geometry[present].is_valid).sum())

    df = df.set_geometry(gpd.GeoSeries([_polygonal(g) for g in df.geometry],
                                       index=df.index, crs=df.crs))
    n_empty = int(df.geometry.isna().sum())
    df = df[df.geometry.notna()]
    if df.crs.is_geographic:
        dense = shapely.segmentize(np.asarray(df.geometry.values), MAX_SEGMENT_DEG)
        df = df.set_geometry(gpd.GeoSeries(dense, index=df.index, crs=df.crs))
    df = df.to_crs(WORK_CRS)
    df = df.set_geometry(gpd.GeoSeries([_polygonal(g) for g in df.geometry],
                                       index=df.index, crs=WORK_CRS))
    df = df[df.geometry.notna()].reset_index(drop=True)

    counts = df["density"].value_counts()
    info = {
        "zip_bytes": path.stat().st_size,
        "n_features_raw": len(raw),
        "n_polygons": len(df),
        "fields": ";".join(columns),
        "crs": crs_note,
        **{f"n_{k.lower()}": int(counts.get(k, 0)) for k in core.DENSITY_RANK},
        "satellites": ";".join(sorted(df["satellite"].dropna().unique())),
        "first_start_utc": df["start_utc"].min(),
        "last_end_utc": df["end_utc"].max(),
        "n_bad_time": int((~df["time_ok"]).sum()),
        "n_invalid_geom": n_invalid,
        "n_dropped_geom": n_empty,
    }
    return df, info


def _empty_polygons() -> gpd.GeoDataFrame:
    raw = pd.DataFrame({c: pd.Series([], dtype=object)
                        for c in ("Satellite", "Start", "End", "Density")})
    return gpd.GeoDataFrame(core.clean_attributes(raw, "2000-01-01"),
                            geometry=gpd.GeoSeries([], crs=WORK_CRS))


def load_days(days, data_dir="data", offline=False):
    """Download (if needed) and read many days.

    Returns (polygons, {day: status}, profile DataFrame).
    """
    days = list(days)
    fetched = download_days(days, data_dir, offline=offline)
    frames, status, rows = [], {}, []
    for day in days:
        state, detail = fetched[day]
        info = {}
        if state in ("cached", "downloaded"):
            try:
                df, info = read_day(zip_path(data_dir, day), day)
                state = "ok" if len(df) else "no_polygons"
                # Features that exist but could not be used are not "no smoke"
                if info["n_features_raw"] and not len(df):
                    state, detail = "read_error", "all geometries unusable"
                if len(df):
                    frames.append(df)
            except Exception as exc:  # one corrupt file doesn't stop the run
                state, detail = "read_error", str(exc)
                print(f"  {day:%Y-%m-%d}: read_error {exc}", file=sys.stderr)
        status[day] = state
        rows.append({"date": day, "status": state, "detail": detail, **info})
    if frames:
        polys = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=WORK_CRS)
    else:
        polys = _empty_polygons()
    return polys, status, pd.DataFrame(rows)


def load_boundary(data_dir="data", path=None, offline=False) -> gpd.GeoDataFrame:
    """US state outlines in WORK_CRS. Pass `path` to use your own file."""
    if path is None:
        path = Path(data_dir) / "boundaries" / "cb_2023_us_state_500k.zip"
        if not path.exists():
            if offline:
                raise RuntimeError(f"offline and {path} is not present")
            state, detail = _fetch(STATES_URL, path)
            if state != "downloaded":
                raise RuntimeError(f"could not download state boundaries: {detail}")
    path = Path(path)
    source = f"zip://{path.resolve()}" if path.suffix == ".zip" else path
    return gpd.read_file(source).to_crs(WORK_CRS)


def _region(states: gpd.GeoDataFrame, code: str) -> gpd.GeoDataFrame:
    region = states[states["STUSPS"] == code.upper()]
    if region.empty:
        raise ValueError(f"no state with code {code!r} in the boundary file")
    return region


# stations

_ALIASES = {
    "station_id": ("station_id", "site_id", "aqs_site_id", "sensor_index", "sensor_id", "id"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng", "long"),
}


def load_stations(paths) -> pd.DataFrame:
    """Read monitor and sensor locations from CSV or parquet (WGS84 degrees).

    Needs an id, latitude and longitude column. An optional `source` column labels
    rows (e.g. aqs, purpleair); otherwise the file name is used.
    """
    frames = []
    for path in map(Path, paths):
        df = (pd.read_parquet(path) if path.suffix == ".parquet"
              else pd.read_csv(path, dtype=str))  # str keeps leading zeros in ids
        lower = {c.strip().lower(): c for c in df.columns}
        chosen = {}
        for target, options in _ALIASES.items():
            found = next((lower[o] for o in options if o in lower), None)
            if found is None:
                raise ValueError(f"{path}: no {target} column (accepted: {options})")
            chosen[target] = df[found]
        out = pd.DataFrame(chosen)
        out["source"] = df[lower["source"]] if "source" in lower else path.stem
        frames.append(out)

    st = pd.concat(frames, ignore_index=True)
    st["latitude"] = pd.to_numeric(st["latitude"], errors="coerce")
    st["longitude"] = pd.to_numeric(st["longitude"], errors="coerce")
    ok = (st["station_id"].notna()
          & st["latitude"].between(-90, 90) & st["longitude"].between(-180, 180)
          & ~((st["latitude"] == 0) & (st["longitude"] == 0)))
    if (~ok).any():
        print(f"warning: dropped {(~ok).sum()} station rows with bad id or coordinates",
              file=sys.stderr)
    st = st[ok].copy()
    st["station_id"] = st["station_id"].astype(str).str.strip()
    odd = (st["latitude"] < 0) | (st["longitude"] > 0)
    if odd.any():
        print(f"warning: {odd.sum()} stations are outside the NW hemisphere; "
              "check for swapped or unsigned coordinates", file=sys.stderr)

    st = st.drop_duplicates(["source", "station_id", "latitude", "longitude"])
    moved = st[st.duplicated(["source", "station_id"], keep=False)]
    if not moved.empty:
        ids = sorted(moved["station_id"].unique())[:10]
        raise ValueError(f"stations listed with more than one location: {ids}")
    st = st.reset_index(drop=True)
    st.insert(0, "station_key", np.arange(len(st), dtype="int64"))
    return st[["station_key", "source", "station_id", "latitude", "longitude"]]


def station_points(stations: pd.DataFrame) -> gpd.GeoDataFrame:
    geometry = gpd.points_from_xy(stations["longitude"], stations["latitude"])
    return gpd.GeoDataFrame(stations.copy(), geometry=geometry, crs=SOURCE_CRS).to_crs(WORK_CRS)


# spatial join

def spatial_pairs(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame) -> pd.DataFrame:
    """(station_key, poly_id) for every station inside or on the edge of a polygon."""
    if points.empty or polys.empty:
        return core.empty_pairs()
    joined = gpd.sjoin(points[["station_key", "geometry"]], polys[["poly_id", "geometry"]],
                       how="inner", predicate="intersects")
    return pd.DataFrame(joined[["station_key", "poly_id"]]).reset_index(drop=True)


def signed_edge_km(points: gpd.GeoDataFrame, polys: gpd.GeoDataFrame) -> np.ndarray:
    """Distance to the outline of the merged polygons: negative inside, positive outside.

    Merging first means borders between overlapping plumes don't count as edges.
    """
    if polys.empty:
        return np.full(len(points), np.nan)
    area = shapely.union_all(np.asarray(polys.geometry.values))
    shapely.prepare(area)
    pts = np.asarray(points.geometry.values)
    dist = shapely.distance(pts, area.boundary) / 1000.0
    return np.where(shapely.intersects(area, pts), -dist, dist)


def _edge_table(points, groups, time_col, edge_km) -> pd.DataFrame:
    """Edge distances for each (time, polygons) group, reusing repeated polygon sets."""
    cache, frames = {}, []
    for when, subset in groups:
        key = tuple(sorted(subset["poly_id"]))
        if key not in cache:
            main = subset[subset["density_rank"] >= core.MAIN_MIN_RANK]
            cache[key] = (signed_edge_km(points, main), signed_edge_km(points, subset))
        main_km, any_km = cache[key]
        frames.append(pd.DataFrame({
            "station_key": points["station_key"].to_numpy(),
            time_col: when,
            "main_edge_km": main_km,
            "any_edge_km": any_km,
        }))
    if not frames:
        return pd.DataFrame(columns=["station_key", time_col, "main_edge_km", "any_edge_km"])
    out = pd.concat(frames, ignore_index=True)
    out["near_main_edge"] = out["main_edge_km"].abs() <= edge_km
    out["near_any_edge"] = out["any_edge_km"].abs() <= edge_km
    return out


def _attach_edges(table, edges, time_col) -> pd.DataFrame:
    if edges.empty:
        return table.assign(main_edge_km=np.nan, any_edge_km=np.nan,
                            near_main_edge=False, near_any_edge=False)
    edges = edges.assign(**{time_col: edges[time_col].astype(table[time_col].dtype)})
    out = table.merge(edges, on=["station_key", time_col], how="left")
    for col in ("near_main_edge", "near_any_edge"):
        out[col] = out[col].astype("boolean").fillna(False).astype(bool)
    return out


def join_exposure(stations: pd.DataFrame, windows: dict, data_dir="data",
                  offline=False, edge_km=EDGE_KM, hourly=True):
    """Build the daily and hourly exposure tables. Returns (daily, hourly, profile).

    hourly=False skips the hourly table (returned as None); worth doing for Task 2,
    where four years of hours is large and most hours have no polygon anyway.
    """
    window_of = {}
    for name, (start, end) in windows.items():
        for day in pd.date_range(start, end, freq="D"):
            window_of.setdefault(day, name)
    days = sorted(window_of)
    # a polygon in a neighbouring file can cover hours of a window day.
    one = pd.Timedelta(days=1)
    padded = sorted({d + k * one for d in days for k in (-1, 0, 1)})

    polys, status, profile = load_days(padded, data_dir, offline=offline)
    points = station_points(stations)
    pairs = spatial_pairs(points, polys)

    daily = core.build_daily(stations, days, status, pairs, polys)

    in_window = polys[polys["date"].isin(days)]
    daily = _attach_edges(
        daily, _edge_table(points, in_window.groupby("date"), "date", edge_km), "date")

    daily.insert(0, "window", daily["date"].map(window_of))
    profile["window"] = profile["date"].map(window_of).fillna("padding")
    order = ["window", "source", "station_id"]
    daily = daily.drop(columns="station_key").sort_values(order + ["date"]).reset_index(drop=True)
    if not hourly:
        return daily, None, profile

    hourly = core.build_hourly(stations, days, status, pairs, polys)
    hours = core.polygon_hours(polys)
    hours = hours[hours["hour_utc"].isin(hourly["hour_utc"])]
    active = polys[["poly_id", "density_rank", "geometry"]].merge(hours, on="poly_id")
    hourly = _attach_edges(
        hourly, _edge_table(points, active.groupby("hour_utc"), "hour_utc", edge_km), "hour_utc")
    hourly.insert(0, "window", hourly["date_utc"].map(window_of))
    hourly = hourly.drop(columns="station_key").sort_values(order + ["hour_utc"])
    return daily, hourly.reset_index(drop=True), profile


# plotting

def plot_day(date, data_dir="data", stations=None, hour_utc=None, region="PA",
             densities=("Light", "Medium", "Heavy", "Unknown"), ax=None,
             label_stations=False, pad_km=40, boundary_path=None, offline=False):
    """Smoke polygons for one day (or one UTC hour) with stations on top.

    stations: DataFrame from load_stations(). Marker colour is the highest density
    covering that station, using the same join as the exposure tables.
    hour_utc: 0-23 to show only polygons active in that hour.
    Returns (figure, axes).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    day = pd.Timestamp(date).normalize()
    wanted = [day] if hour_utc is None else [day - pd.Timedelta(days=1), day]
    polys, status, _ = load_days(wanted, data_dir, offline=offline)
    if status[day] not in ("ok", "no_polygons"):
        raise RuntimeError(f"no usable HMS file for {day:%Y-%m-%d}: {status[day]}")

    if hour_utc is not None:
        when = day.tz_localize("UTC") + pd.Timedelta(hours=int(hour_utc))
        hours = core.polygon_hours(polys)
        polys = polys[polys["poly_id"].isin(hours.loc[hours["hour_utc"] == when, "poly_id"])]
    nothing_drawn = polys.empty
    polys = polys[polys["density"].isin(densities)].sort_values("density_rank")

    states = load_boundary(data_dir, boundary_path, offline=offline)
    focus = _region(states, region)
    xmin, ymin, xmax, ymax = focus.total_bounds
    pad = pad_km * 1000

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 8))
    else:
        fig = ax.figure

    # Drawn lightest first so heavier plumes stay visible on top.
    for density, group in polys.groupby("density_rank", sort=True):
        name = core.RANK_NAME[density]
        group.plot(ax=ax, color=COLORS[name], alpha=0.6, edgecolor=COLORS[name], zorder=1)
    states.boundary.plot(ax=ax, color="#777777", linewidth=0.6, zorder=2)
    focus.boundary.plot(ax=ax, color="black", linewidth=1.6, zorder=3)

    handles = [Patch(color=COLORS[n], alpha=0.6, label=f"{n} smoke")
               for n in ("Light", "Medium", "Heavy", "Unknown")
               if (polys["density"] == n).any()]

    if stations is not None and len(stations):
        points = station_points(stations)
        pairs = spatial_pairs(points, polys).merge(
            pd.DataFrame(polys[["poly_id", "density_rank"]]), on="poly_id")
        best = points["station_key"].map(pairs.groupby("station_key")["density_rank"].max())
        colors = [COLORS[core.RANK_NAME[int(r)]] if pd.notna(r) else "white" for r in best]
        points.plot(ax=ax, color=colors, edgecolor="black", markersize=36, zorder=4)
        if label_stations:
            for sid, geom in zip(points["station_id"], points.geometry):
                if xmin - pad <= geom.x <= xmax + pad and ymin - pad <= geom.y <= ymax + pad:
                    ax.annotate(sid, (geom.x, geom.y), xytext=(3, 3),
                                textcoords="offset points", fontsize=7, zorder=5)
        handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white",
                              markeredgecolor="black",
                              label="station (fill = density; white = none)"))

    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    ax.set_axis_off()
    when_text = "all analysis times" if hour_utc is None else f"{int(hour_utc):02d}:00 UTC hour"
    title = f"NOAA HMS smoke over {region.upper()}, {day:%Y-%m-%d} ({when_text})"
    if nothing_drawn:
        title += "\nNo HMS polygons for this period (not proof of clear air)"
    ax.set_title(title)
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                  ncol=3, frameon=False)
    return fig, ax


# command line interactions

def _windows(args) -> dict:
    if not args.window:
        return TASKS[args.task]
    chosen = {}
    for item in args.window:
        if "=" in item:
            name, span = item.split("=", 1)
            chosen[name] = tuple(span.split(":"))
        elif item in WINDOWS:
            chosen[item] = WINDOWS[item]
        else:
            raise SystemExit(f"unknown window {item!r}; use one of {list(WINDOWS)} "
                             "or NAME=YYYY-MM-DD:YYYY-MM-DD")
    return chosen


def _window_days(windows) -> list:
    return sorted({d for start, end in windows.values() for d in pd.date_range(start, end)})


def _report_gaps(profile: pd.DataFrame) -> int:
    """Print days without usable data. Returns the number of fixable failures."""
    for state in ("missing", "no_polygons", "read_error", "download_error", "not_downloaded"):
        days = profile.loc[profile["status"] == state, "date"]
        if len(days):
            shown = ", ".join(f"{d:%Y-%m-%d}" for d in days[:15])
            print(f"{state}: {len(days)} day(s): {shown}{' ...' if len(days) > 15 else ''}")
    return int(profile["status"].isin(["read_error", "download_error", "not_downloaded"]).sum())


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default="data")
    common.add_argument("--out-dir", default="output")
    common.add_argument("--offline", action="store_true", help="use only files on disk")
    common.add_argument("--boundary", help="state boundary file with a STUSPS column")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "profile", "join"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("--task", choices=list(TASKS), default="task1",
                       help="task1: 155 days (default); task2: every day 2022-2025")
        p.add_argument("--window", action="append",
                       help="NAME, or NAME=YYYY-MM-DD:YYYY-MM-DD; replaces --task")
        if name == "join":
            p.add_argument("--no-hourly", action="store_true", help="skip the hourly table")
            p.add_argument("--stations", nargs="+", required=True)
            p.add_argument("--edge-km", type=float, default=EDGE_KM)
            p.add_argument("--allow-gaps", action="store_true",
                           help="write output even if files failed to download or read")
    p = sub.add_parser("plot-day", parents=[common])
    p.add_argument("--date", required=True)
    p.add_argument("--hour", type=int, choices=range(24), metavar="0-23")
    p.add_argument("--stations", nargs="+")
    p.add_argument("--labels", action="store_true")
    p.add_argument("--region", default="PA")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)

    if args.command == "plot-day":
        import matplotlib
        matplotlib.use("Agg")
        stations = load_stations(args.stations) if args.stations else None
        fig, _ = plot_day(args.date, args.data_dir, stations=stations, hour_utc=args.hour,
                          region=args.region, label_stations=args.labels,
                          boundary_path=args.boundary, offline=args.offline)
        out.mkdir(parents=True, exist_ok=True)
        suffix = "" if args.hour is None else f"_{args.hour:02d}z"
        target = out / f"smoke_{args.region.upper()}_{pd.Timestamp(args.date):%Y%m%d}{suffix}.png"
        fig.savefig(target, dpi=160, bbox_inches="tight")
        _, info = read_day(zip_path(args.data_dir, pd.Timestamp(args.date)), args.date)
        for key, value in info.items():
            print(f"{key:>16}: {value}")
        print(f"saved {target}")
        return 0

    windows = _windows(args)
    if args.command == "download":
        result = download_days(_window_days(windows), args.data_dir, offline=args.offline)
        summary = pd.DataFrame([{"date": d, "status": s} for d, (s, _) in result.items()])
        print(summary["status"].value_counts().to_string())
        return 1 if _report_gaps(summary) else 0

    if args.command == "profile":
        try:
            focus = _region(load_boundary(args.data_dir, args.boundary, args.offline), "PA")
            shape = shapely.union_all(np.asarray(focus.geometry.values))
        except RuntimeError as exc:
            shape = None
            print(f"warning: skipped Pennsylvania counts: {exc}", file=sys.stderr)
        parts = []
        for name, (start, end) in windows.items():
            polys, _, prof = load_days(list(pd.date_range(start, end)), args.data_dir,
                                       offline=args.offline)
            prof.insert(1, "window", name)
            if shape is not None:
                over = polys[polys.intersects(shape)]
                usable = prof["status"].isin(["ok", "no_polygons"])
                for col, subset in (("pa_polygons_any", over),
                                    ("pa_polygons_main",
                                     over[over["density_rank"] >= core.MAIN_MIN_RANK])):
                    counts = prof["date"].map(subset.groupby("date").size()).fillna(0)
                    prof[col] = counts.astype("Int64").where(usable)
            parts.append(prof)
            del polys
        profile = pd.concat(parts, ignore_index=True)
        out.mkdir(parents=True, exist_ok=True)
        if "zip_bytes" in profile:
            size = profile["zip_bytes"].sum() / 1e6
            print(f"{len(profile)} days, {size:.1f} MB of zips, "
                  f"{int(profile['n_polygons'].fillna(0).sum())} polygons")
            print(f"largest day: {profile['zip_bytes'].max() / 1e6:.2f} MB")
        if {"n_light", "n_medium", "n_heavy"} <= set(profile.columns):
            print("polygons by class: " + ", ".join(
                f"{c} {int(profile['n_' + c.lower()].fillna(0).sum())}"
                for c in ("Light", "Medium", "Heavy")))
        profile.to_csv(out / "hms_profile.csv", index=False)
        failures = _report_gaps(profile)
        if "pa_polygons_main" in profile:
            smoky = profile[profile["pa_polygons_main"].fillna(0) > 0]
            print("days with Medium/Heavy over PA, by window:")
            for name in windows:
                total = (profile["window"] == name).sum()
                print(f"  {name}: {(smoky['window'] == name).sum()} of {total}")
        print(f"saved {out / 'hms_profile.csv'}")
        return 1 if failures else 0

    stations = load_stations(args.stations)
    print(f"{len(stations)} stations")
    daily, hourly, profile = join_exposure(
        stations, windows, args.data_dir, offline=args.offline, edge_km=args.edge_km,
        hourly=not args.no_hourly)
    if _report_gaps(profile) and not args.allow_gaps:
        print("not writing output: fix the failures above or pass --allow-gaps", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out / "smoke_exposure.parquet", index=False)
    if hourly is not None:
        hourly.to_parquet(out / "smoke_exposure_hourly.parquet", index=False)
    profile.to_csv(out / "hms_profile.csv", index=False)
    print(daily.groupby(["window", "density"], dropna=False).size().to_string())
    print(f"saved {len(daily)} daily and {0 if hourly is None else len(hourly)} hourly rows "
          f"to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
