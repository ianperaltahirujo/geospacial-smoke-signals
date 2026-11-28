"""End-to-end test on a synthetic HMS zip. Skipped if geopandas is not installed."""
import zipfile

import pandas as pd
import pytest

gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
from shapely.geometry import box  # noqa: E402

import hms_smoke as hs  # noqa: E402


def write_zip(data_dir, day, rows):
    """rows: list of (density, geometry)."""
    target = hs.zip_path(data_dir, day)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"src_{day:%Y%m%d}"
    tmp.mkdir()
    stamp = f"{day:%Y%j}"
    gdf = gpd.GeoDataFrame(
        {"Satellite": "GOES-EAST", "Start": f"{stamp} 1200", "End": f"{stamp} 1500",
         "Density": [d for d, _ in rows]},
        geometry=[g for _, g in rows], crs="EPSG:4326")
    gdf.to_file(tmp / f"{target.stem}.shp")
    with zipfile.ZipFile(target, "w") as z:
        for f in tmp.iterdir():
            z.write(f, f.name)


@pytest.fixture
def setup(tmp_path):
    day = pd.Timestamp("2023-06-28")
    for d in (day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)):
        write_zip(tmp_path, d, [("Light", box(-80, 39.5, -76, 42)),
                                ("Heavy", box(-79, 40, -78, 41))])
    csv = tmp_path / "monitors.csv"
    csv.write_text("site_id,lat,lon\n"
                   "001,40.5,-78.5\n"    # inside both
                   "002,40.5,-77.0\n"    # light only
                   "003,40.5,-74.0\n"    # outside
                   "004,40.5,-78.001\n")  # just inside the heavy edge
    return tmp_path, hs.load_stations([csv]), day


def test_join(setup):
    data_dir, stations, day = setup
    windows = {"t": (str(day.date()), str(day.date()))}
    daily, hourly, _ = hs.join_exposure(stations, windows, data_dir, offline=True)
    d = daily.set_index("station_id")
    assert list(d.loc[["001", "002", "003", "004"], "density"]) == [
        "Heavy", "Light", "None", "Heavy"]
    assert d.loc["001", "overlap_flag"] and not d.loc["002", "overlap_flag"]
    assert d.loc["004", "near_main_edge"] and d.loc["004", "main_edge_km"] < 0
    assert not d.loc["001", "near_main_edge"]
    assert d.loc["003", "main_edge_km"] > 100
    assert len(hourly) == 4 * 24
    assert hourly["smoke_main"].sum() == 2 * 3
    daily.to_parquet(data_dir / "d.parquet")
    hourly.to_parquet(data_dir / "h.parquet")


def test_missing_day_stays_unknown(setup):
    data_dir, stations, _ = setup
    windows = {"t": ("2023-07-10", "2023-07-10")}
    daily, hourly, _ = hs.join_exposure(stations, windows, data_dir, offline=True)
    assert daily["density"].isna().all() and hourly["smoke_main"].isna().all()


def test_plot(setup):
    data_dir, stations, day = setup
    states = gpd.GeoDataFrame({"STUSPS": ["PA"]}, geometry=[box(-80.5, 39.7, -74.7, 42.3)],
                              crs="EPSG:4326")
    boundary = data_dir / "states.geojson"
    states.to_file(boundary, driver="GeoJSON")
    for hour in (None, 13, 3):
        fig, _ = hs.plot_day(day, data_dir, stations=stations, hour_utc=hour,
                             boundary_path=boundary, offline=True, label_stations=True)
        fig.savefig(data_dir / "p.png")
