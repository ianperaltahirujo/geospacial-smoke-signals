import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import matplotlib.pyplot as plt

API_KEY = os.getenv("PURPLEAIR_API_KEY")
BASE_URL = "https://api.purpleair.com/v1"

PA_BBOX = {
    "nwlat": 42.27,
    "nwlng": -80.52,
    "selat": 39.72,
    "selng": -74.69,
}

EVENT_WINDOWS = [
    ("june_2023", "2023-06-01T00:00:00Z", "2023-06-30T23:00:00Z"),
    ("aug_2025",  "2025-08-01T00:00:00Z", "2025-08-31T23:00:00Z"),
]

MAX_SENSORS = 35
COLLOCATION_STRICT_M = 50.0     # Proposal / Barkjohn et al. (2021) strict rule
COLLOCATION_EVAL_M = 1000.0     # 1 km neighborhood validation fallback in PA
PROJECTED_CRS = "EPSG:5070"     # NAD83 / Conus Albers (meters)


def get_headers() -> dict:
    if not API_KEY:
        raise EnvironmentError(
            "PURPLEAIR_API_KEY is not set. Run: $env:PURPLEAIR_API_KEY='your_key'"
        )
    return {"X-API-Key": API_KEY}


def fetch_pa_sensors(raw_dir: Path) -> pd.DataFrame:
    cache_path = raw_dir / "pa_candidate_sensors.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    url = f"{BASE_URL}/sensors"
    params = {
        "fields": "sensor_index,name,latitude,longitude,altitude,date_created,last_seen",
        "location_type": 0,
        **PA_BBOX,
    }
    resp = requests.get(url, headers=get_headers(), params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    df = pd.DataFrame(payload["data"], columns=payload["fields"])
    june_2023_unix = int(pd.Timestamp("2023-06-01T00:00:00Z").timestamp())
    df = df[
        (df["date_created"] <= june_2023_unix)
        & (df["last_seen"] >= june_2023_unix)
    ].copy()

    df.to_csv(cache_path, index=False)
    return df


def select_target_sensors(
    pa_sensors: pd.DataFrame, aqs_stations_path: Path, max_sensors: int = MAX_SENSORS
) -> pd.DataFrame:
    gdf_pa = gpd.GeoDataFrame(
        pa_sensors,
        geometry=gpd.points_from_xy(pa_sensors["longitude"], pa_sensors["latitude"]),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    aqs = pd.read_parquet(aqs_stations_path)
    aqs = aqs[aqs["source"] == "AQS"].copy()
    gdf_aqs = gpd.GeoDataFrame(
        aqs,
        geometry=gpd.points_from_xy(aqs["lon"], aqs["lat"]),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    nearest = gpd.sjoin_nearest(
        gdf_pa,
        gdf_aqs[["station_id", "site_id", "county_name", "geometry"]],
        how="left",
        distance_col="dist_to_aqs_m",
    )
    nearest = nearest.sort_values("dist_to_aqs_m").drop_duplicates("sensor_index")

    # Prioritize all sensors within 1 km of AQS (for validation) + Centre County
    near_aqs = nearest[nearest["dist_to_aqs_m"] <= COLLOCATION_EVAL_M].copy()
    centre = nearest[
        (nearest["county_name"] == "Centre")
        & (~nearest["sensor_index"].isin(near_aqs["sensor_index"]))
    ].head(3)

    priority = pd.concat([near_aqs, centre], ignore_index=True).drop_duplicates("sensor_index")
    remaining_slots = max(0, max_sensors - len(priority))

    others = nearest[~nearest["sensor_index"].isin(priority["sensor_index"])].copy()
    if len(others) > remaining_slots and remaining_slots > 0:
        others = others.sort_values(["latitude", "longitude"])
        idx = np.linspace(0, len(others) - 1, remaining_slots, dtype=int)
        sampled_others = others.iloc[idx]
    else:
        sampled_others = others.head(remaining_slots)

    selected = pd.concat([priority, sampled_others], ignore_index=True).head(max_sensors)
    return pd.DataFrame(selected.drop(columns=["geometry", "index_right"], errors="ignore"))


def fetch_sensor_history(sensor_index: int, start_iso: str, end_iso: str) -> pd.DataFrame:
    url = f"{BASE_URL}/sensors/{sensor_index}/history"
    params = {
        "start_timestamp": int(pd.Timestamp(start_iso).timestamp()),
        "end_timestamp": int(pd.Timestamp(end_iso).timestamp()),
        "average": 60,
        "fields": "pm2.5_cf_1,pm2.5_cf_1_a,pm2.5_cf_1_b,humidity",
    }
    resp = requests.get(url, headers=get_headers(), params=params, timeout=30)
    if resp.status_code == 429:
        time.sleep(5)
        resp = requests.get(url, headers=get_headers(), params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if not payload.get("data"):
        return pd.DataFrame()

    df = pd.DataFrame(payload["data"], columns=payload["fields"])
    df["sensor_index"] = sensor_index
    return df


def pull_all_history(selected_sensors: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    frames = []
    total_calls = len(selected_sensors) * len(EVENT_WINDOWS)
    call_num = 0

    for _, row in selected_sensors.iterrows():
        s_idx = int(row["sensor_index"])
        for window_name, start_iso, end_iso in EVENT_WINDOWS:
            call_num += 1
            cache_file = raw_dir / f"pa_{s_idx}_{window_name}.csv"
            if cache_file.exists() and cache_file.stat().st_size > 2:
                df = pd.read_csv(cache_file)
            else:
                print(f"  [{call_num}/{total_calls}] Pulling sensor {s_idx} ({window_name})...")
                df = fetch_sensor_history(s_idx, start_iso, end_iso)
                df.to_csv(cache_file, index=False)
                time.sleep(0.35)
            if not df.empty:
                df["event_window"] = window_name
                frames.append(df)

    if not frames:
        raise RuntimeError("No PurpleAir history rows returned.")
    return pd.concat(frames, ignore_index=True)


def assign_aqi_category(pm25: pd.Series) -> pd.Series:
    bins = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
    labels = [
        "Good",
        "Moderate",
        "Unhealthy for Sensitive Groups",
        "Unhealthy",
        "Very Unhealthy",
        "Hazardous",
    ]
    return pd.cut(pm25, bins=bins, labels=labels).astype("string")


def clean_and_correct(raw_df: pd.DataFrame, sensors_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df["time_utc"] = pd.to_datetime(df["time_stamp"], unit="s", utc=True).dt.floor("h")
    df["date_local"] = df["time_utc"].dt.tz_convert("America/New_York").dt.date

    a = pd.to_numeric(df["pm2.5_cf_1_a"], errors="coerce")
    b = pd.to_numeric(df["pm2.5_cf_1_b"], errors="coerce")
    pm_raw = pd.to_numeric(df["pm2.5_cf_1"], errors="coerce")
    rh = pd.to_numeric(df["humidity"], errors="coerce")

    abs_diff = (a - b).abs()
    mean_ab = (a + b) / 2.0
    rel_diff = abs_diff / mean_ab.replace(0, np.nan)

    valid_ab = a.notna() & b.notna() & ((abs_diff <= 5.0) | (rel_diff <= 0.70))
    valid_rh = rh.between(0, 100)
    valid_pm = pm_raw.between(0, 1000)

    df["qc_flag"] = np.where(valid_ab & valid_rh & valid_pm, "", "AB_DISAGREE_OR_RANGE")

    corr = (0.524 * pm_raw - 0.0862 * rh + 5.75).clip(lower=0.0)
    df["pm25_ugm3"] = np.where(df["qc_flag"] == "", pm_raw, np.nan)
    df["pm25_corrected"] = np.where(df["qc_flag"] == "", corr, np.nan)

    meta = sensors_df[["sensor_index", "latitude", "longitude"]].drop_duplicates("sensor_index")
    df = df.merge(meta, on="sensor_index", how="left")

    station_id = "PA_" + df["sensor_index"].astype(str)
    out = pd.DataFrame({
        "station_id": station_id,
        "site_id": station_id,
        "source": "PurpleAir",
        "lat": df["latitude"].astype("float64"),
        "lon": df["longitude"].astype("float64"),
        "time_utc": df["time_utc"].astype("datetime64[us, UTC]"),
        "date_local": df["date_local"],
        "pm25_ugm3": df["pm25_ugm3"].astype("float64"),
        "pm25_corrected": df["pm25_corrected"].astype("float64"),
        "qc_flag": df["qc_flag"].astype(str),
    })

    return (
        out.sort_values(["station_id", "time_utc"])
        .drop_duplicates(subset=["station_id", "time_utc"], keep="first")
        .reset_index(drop=True)
    )


def build_collocation_table(
    pa_stations: pd.DataFrame, aqs_stations_path: Path
) -> pd.DataFrame:
    aqs = pd.read_parquet(aqs_stations_path)
    aqs = aqs[aqs["source"] == "AQS"].copy()

    gdf_pa = gpd.GeoDataFrame(
        pa_stations,
        geometry=gpd.points_from_xy(pa_stations["lon"], pa_stations["lat"]),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    gdf_aqs = gpd.GeoDataFrame(
        aqs,
        geometry=gpd.points_from_xy(aqs["lon"], aqs["lat"]),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    matched = gpd.sjoin_nearest(
        gdf_pa[["station_id", "geometry"]],
        gdf_aqs[["station_id", "site_id", "county_name", "geometry"]].rename(
            columns={"station_id": "aqs_station_id", "site_id": "aqs_site_id"}
        ),
        how="left",
        max_distance=COLLOCATION_EVAL_M,
        distance_col="distance_m",
    )

    matched = (
        matched.drop(columns=["geometry", "index_right"], errors="ignore")
        .sort_values("distance_m")
        .drop_duplicates("station_id", keep="first")
        .rename(columns={"station_id": "pa_station_id"})
        .reset_index(drop=True)
    )
    matched["is_collocated_50m"] = matched["distance_m"].notna() & (matched["distance_m"] <= COLLOCATION_STRICT_M)
    matched["is_within_1km"] = matched["distance_m"].notna() & (matched["distance_m"] <= COLLOCATION_EVAL_M)
    return matched


def validate_collocation(
    pa_hourly: pd.DataFrame,
    collocation_df: pd.DataFrame,
    aqs_hourly_path: Path,
    proc_dir: Path,
    fig_dir: Path,
) -> pd.DataFrame:
    aqs_hr = pd.read_parquet(aqs_hourly_path)
    pairs = collocation_df[collocation_df["is_within_1km"]]

    merged = (
        pa_hourly.merge(pairs, left_on="station_id", right_on="pa_station_id", how="inner")
        .merge(
            aqs_hr[["station_id", "time_utc", "pm25_ugm3"]].rename(
                columns={"station_id": "aqs_station_id", "pm25_ugm3": "aqs_pm25"}
            ),
            on=["aqs_station_id", "time_utc"],
            how="inner",
        )
        .dropna(subset=["pm25_ugm3", "pm25_corrected", "aqs_pm25"])
    )

    if merged.empty:
        print("Warning: 0 overlapping hours found within 1 km.")
        return merged

    raw_err = merged["pm25_ugm3"] - merged["aqs_pm25"]
    corr_err = merged["pm25_corrected"] - merged["aqs_pm25"]

    summary = pd.DataFrame([
        {
            "stage": "Raw PurpleAir (cf_1)",
            "radius_m": int(COLLOCATION_EVAL_M),
            "n_hours": int(len(merged)),
            "n_pairs": int(merged[["pa_station_id", "aqs_station_id"]].drop_duplicates().shape[0]),
            "rmse_ugm3": round(float(np.sqrt(np.mean(raw_err ** 2))), 3),
            "bias_ugm3": round(float(np.mean(raw_err)), 3),
        },
        {
            "stage": "Barkjohn (2021) Corrected",
            "radius_m": int(COLLOCATION_EVAL_M),
            "n_hours": int(len(merged)),
            "n_pairs": int(merged[["pa_station_id", "aqs_station_id"]].drop_duplicates().shape[0]),
            "rmse_ugm3": round(float(np.sqrt(np.mean(corr_err ** 2))), 3),
            "bias_ugm3": round(float(np.mean(corr_err)), 3),
        },
    ])
    summary.to_csv(proc_dir / "purpleair_collocation_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    max_val = max(merged["aqs_pm25"].max(), merged["pm25_ugm3"].max()) * 1.05

    for ax, col, title, color in [
        (axes[0], "pm25_ugm3", "Before Correction (Raw cf_1)", "#d95f02"),
        (axes[1], "pm25_corrected", "After Barkjohn (2021) Correction", "#1b9e77"),
    ]:
        ax.scatter(merged["aqs_pm25"], merged[col], alpha=0.25, s=14, color=color)
        ax.plot([0, max_val], [0, max_val], "k--", lw=1, label="1:1 line")
        ax.set_title(title)
        ax.set_xlabel("EPA AQS PM2.5 (µg/m³)")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("PurpleAir PM2.5 (µg/m³)")
    fig.suptitle(
        f"Nearest-Monitor PurpleAir vs. EPA AQS (<1 km, n={len(merged)} hrs)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0, 0.035, 1, 1))
    fig.text(0.99, 0.008, "Data from PurpleAir (purpleair.com)", ha="right",
             va="bottom", fontsize=9, color="#444444")
    plt.savefig(fig_dir / "purpleair_correction_validation.png", dpi=200)
    plt.close(fig)

    print("\n=== NEAREST-MONITOR VALIDATION (<1 km; 0 pairs <=50m in PA) ===")
    print(summary.to_string(index=False))
    return merged


def run_purpleair_pipeline(data_root: Path = Path("data")) -> None:
    raw_dir = data_root / "raw" / "purpleair"
    proc_dir = data_root / "processed"
    fig_dir = Path("figures")
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    aqs_stations_file = proc_dir / "stations.parquet"
    aqs_hourly_file = proc_dir / "aqs_hourly.parquet"

    print("1. Discovering Pennsylvania PurpleAir outdoor sensors...")
    all_pa = fetch_pa_sensors(raw_dir)
    target_pa = select_target_sensors(all_pa, aqs_stations_file, max_sensors=MAX_SENSORS)
    n_50m = int((target_pa["dist_to_aqs_m"] <= COLLOCATION_STRICT_M).sum())
    n_1km = int((target_pa["dist_to_aqs_m"] <= COLLOCATION_EVAL_M).sum())
    print(f"   Found {len(all_pa)} active PA sensors; selected {len(target_pa)} ({n_50m} <=50m, {n_1km} <=1km of AQS).")

    print("2. Pulling scoped hourly history (June 2023 & Aug 2025)...")
    raw_history = pull_all_history(target_pa, raw_dir)

    print("3. Applying Channel A/B QC & Barkjohn (2021) EPA correction...")
    pa_hourly = clean_and_correct(raw_history, target_pa)
    pa_hourly.to_parquet(proc_dir / "purpleair_hourly.parquet", index=False)

    valid_hr = pa_hourly[pa_hourly["qc_flag"] == ""].copy()
    daily = (
        valid_hr.groupby(["station_id", "site_id", "source", "lat", "lon", "date_local"], as_index=False)
        .agg(
            pm25_ugm3=("pm25_ugm3", "mean"),
            pm25_corrected=("pm25_corrected", "mean"),
            n_valid_hours=("pm25_corrected", "count"),
        )
    )
    daily = daily[daily["n_valid_hours"] >= 18].copy()
    daily["aqi_category"] = assign_aqi_category(daily["pm25_corrected"])
    daily.to_parquet(proc_dir / "purpleair_daily.parquet", index=False)

    pa_stations = (
        pa_hourly.groupby(["station_id", "site_id", "source", "lat", "lon"], as_index=False)
        .agg(
            first_utc=("time_utc", "min"),
            last_utc=("time_utc", "max"),
            n_hours=("time_utc", "count"),
        )
    )
    pa_stations["datum"] = "WGS84"
    pa_stations["state_name"] = "Pennsylvania"
    pa_stations.to_parquet(proc_dir / "purpleair_stations.parquet", index=False)

    print("4. Running projected collocation & RMSE validation...")
    collocation = build_collocation_table(pa_stations, aqs_stations_file)
    collocation.to_parquet(proc_dir / "purpleair_aqs_collocation.parquet", index=False)
    validate_collocation(pa_hourly, collocation, aqs_hourly_file, proc_dir, fig_dir)

    print("\n=== PURPLEAIR PIPELINE SUMMARY ===")
    print(f"purpleair_stations.parquet:        {len(pa_stations)} sensors")
    print(f"purpleair_hourly.parquet:          {len(pa_hourly):,} hourly rows ({(pa_hourly['qc_flag'] == '').sum():,} valid)")
    print(f"purpleair_daily.parquet:           {len(daily):,} valid daily rows (>=18 hrs)")
    print(f"purpleair_aqs_collocation.parquet: {int(collocation['is_collocated_50m'].sum())} strict <=50m; {int(collocation['is_within_1km'].sum())} within 1km")


if __name__ == "__main__":
    run_purpleair_pipeline()
