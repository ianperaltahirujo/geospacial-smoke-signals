"""Task 2 experiments: add one feature group at a time to set B and compare with persistence.

    python -m task2.experiments --processed data/processed --smoke data/processed/task2_smoke --raw data/raw --out output/task2

Every feature is known by the end of day t. "evening" comes from aqs_hourly.parquet and
"out_of_state" from the national EPA daily files. The daily PA table leaves both out.
Logistic regression (C = 0.1, as tuned in run.py) is scored as is and with the Good and
USG+ probabilities scaled by factors picked on out-of-fold predictions. About 4 minutes.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict

from . import evaluate, features

DAY = pd.Timedelta(days=1)
NEAR_STATES = {"36": "NY", "34": "NJ", "10": "DE", "24": "MD", "54": "WV", "39": "OH", "51": "VA"}
UTC_TO_LOCAL = pd.Timedelta(hours=-5)  # AQS days use standard time all year

GROUPS = {
    "calendar": ["tdow_sin", "tdow_cos", "doy2_sin", "doy2_cos", "t_holiday"],
    "history": ["pm25_lag3", "pm25_max7", "pm25_std7", "usg_7", "state_mean_lag1",
                "state_max_lag1", "state_change"],
    "pa_neighbors": ["nb_mean", "nb_max"],
    "smoke_dynamics": ["dens_lag2", "smoke_days3", "share_main_lag1", "share_change"],
    "climatology": ["clim", "anom"],
    "evening": ["eve", "last3", "hmax", "eve_minus_morn"],
    "out_of_state": ["out_mean300", "out_max300", "out_west_mean", "out_west_max",
                     "out_west_change", "out_west_minus_here"],
}
A, B = features.FEATURE_SETS["A_monitors"], features.FEATURE_SETS["B_monitors_hms"]
VARIANTS = {"A": A, "B": B, **{f"B+{g}": B + cols for g, cols in GROUPS.items()},
            "B+evening+out_of_state": B + GROUPS["evening"] + GROUPS["out_of_state"],
            "A+evening+out_of_state": A + GROUPS["evening"] + GROUPS["out_of_state"],
            "B+all": B + sum(GROUPS.values(), [])}
REGRESSION_VARIANTS = ("B", "B+evening+out_of_state")


def km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Distance from every point of set 1 (rows) to every point of set 2 (columns)."""
    la1, lo1, la2, lo2 = (np.radians(np.asarray(v, float)) for v in (lat1, lon1, lat2, lon2))
    a = (np.sin((la1[:, None] - la2) / 2) ** 2
         + np.cos(la1)[:, None] * np.cos(la2) * np.sin((lo1[:, None] - lo2) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def nearby(values: pd.DataFrame, mask: np.ndarray, columns, prefix: str) -> pd.DataFrame:
    """Mean and max per date over the sites (rows of mask) linked to each column."""
    v, has = values.to_numpy(), values.notna().to_numpy()
    n = has @ mask
    mean = (np.nan_to_num(v) @ mask) / np.where(n > 0, n, np.nan)
    with np.errstate(all="ignore"):
        mx = np.stack([np.nanmax(np.where(mask[:, j], v, np.nan), axis=1) if mask[:, j].any()
                       else np.full(len(v), np.nan) for j in range(mask.shape[1])], axis=1)
    return pd.concat({f"{prefix}_mean": pd.DataFrame(mean, values.index, columns).stack(),
                      f"{prefix}_max": pd.DataFrame(mx, values.index, columns).stack()},
                     axis=1).rename_axis(["date", "station_id"]).reset_index()


def hourly_shape(hourly: pd.DataFrame) -> pd.DataFrame:
    """Evening mean (18-23 h), last three hours, peak, and evening minus morning (6-11 h)."""
    hour = (hourly["time_utc"] + UTC_TO_LOCAL).dt.hour
    v = hourly["pm25_corrected"]
    out = hourly.assign(date=pd.to_datetime(hourly["date_local"]), eve=v.where(hour >= 18),
                        morn=v.where(hour.between(6, 11)), last=v.where(hour >= 21)).groupby(
        ["station_id", "date"]).agg(eve=("eve", "mean"), morn=("morn", "mean"),
                                    last3=("last", "mean"), hmax=("pm25_corrected", "max"))
    out["eve_minus_morn"] = out["eve"] - out.pop("morn")
    return out.reset_index()


def out_of_state(raw_dir, stations: pd.DataFrame) -> pd.DataFrame:
    """Neighboring-state monitors within 300 km of each PA monitor: all, and those at
    least half a degree west, where smoke usually comes from."""
    parts = []
    for path in sorted(Path(raw_dir).glob("daily_88101_*.zip")):
        d = pd.read_csv(path, dtype={"State Code": str, "County Code": str, "Site Num": str},
                        usecols=["State Code", "County Code", "Site Num", "Latitude", "Longitude",
                                 "Date Local", "Arithmetic Mean", "Observation Percent", "Event Type"])
        parts.append(d[d["State Code"].isin(NEAR_STATES) & (d["Observation Percent"] >= 75)
                       & (d["Event Type"] != "Excluded")])
    d = pd.concat(parts)
    d["site"] = d["State Code"] + "-" + d["County Code"] + "-" + d["Site Num"]
    d["date"] = pd.to_datetime(d["Date Local"])
    values = d.pivot_table(index="date", columns="site", values="Arithmetic Mean")
    sites = d.drop_duplicates("site").set_index("site").loc[values.columns]
    dist = km(sites["Latitude"], sites["Longitude"], stations["lat"], stations["lon"])
    west = sites["Longitude"].to_numpy()[:, None] < stations["lon"].to_numpy() - 0.5
    near = (dist < 300).astype(float)
    return nearby(values, near, stations.index, "out").merge(
        nearby(values, near * west, stations.index, "out_west"), on=["date", "station_id"]) \
        .rename(columns={"out_mean": "out_mean300", "out_max": "out_max300"})


def add_features(raw: pd.DataFrame, processed, raw_dir) -> pd.DataFrame:
    """Every group but climatology, which needs the training years and is added in run()."""
    d = raw.sort_values(["station_id", "date"]).reset_index(drop=True)
    d["usg"] = (features.to_class(d["aqi_category"]) == 2).astype(float)
    by_station = d.set_index("date").groupby("station_id")
    d["pm25_next"] = features._shift(d, "pm25", -1)
    d["pm25_lag3"] = features._shift(d, "pm25", 3)
    d["pm25_max7"] = by_station["pm25"].rolling("7D").max().to_numpy()
    d["pm25_std7"] = by_station["pm25"].rolling("7D").std().to_numpy()
    d["usg_7"] = by_station["usg"].rolling("7D").sum().to_numpy()
    state_mean, state_max = d.groupby("date")["pm25"].mean(), d.groupby("date")["pm25"].max()
    d["state_mean_lag1"] = (d["date"] - DAY).map(state_mean)
    d["state_max_lag1"] = (d["date"] - DAY).map(state_max)
    d["state_change"] = d["date"].map(state_mean) - d["state_mean_lag1"]

    tomorrow, doy = d["date"] + DAY, d["date"].dt.day_of_year
    d["tdow_sin"] = np.sin(2 * np.pi * tomorrow.dt.dayofweek / 7)
    d["tdow_cos"] = np.cos(2 * np.pi * tomorrow.dt.dayofweek / 7)
    d["doy2_sin"], d["doy2_cos"] = np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25)
    d["t_holiday"] = (((tomorrow.dt.month == 7) & tomorrow.dt.day.isin([4, 5]))
                      | ((tomorrow.dt.month == 1) & (tomorrow.dt.day == 1))).astype(float)

    d["dens"] = d["density"].astype("object").map(features.DENSITY_RANK).astype(float)
    d["dens_lag2"] = features._shift(d, "dens", 2)
    d["smoke_days3"] = sum((features._shift(d, "dens", k) >= 1).astype(float) for k in (0, 1, 2))
    share = (d["dens"] >= 2).astype(float).where(d["dens"].notna()).groupby(d["date"]).mean()
    d["share_main_lag1"] = (d["date"] - DAY).map(share)
    d["share_change"] = d["date"].map(share) - d["share_main_lag1"]

    stations = pd.read_parquet(Path(processed) / "stations.parquet").drop_duplicates(
        "station_id").set_index("station_id").loc[sorted(d["station_id"].unique()), ["lat", "lon"]]
    pa = d.pivot_table(index="date", columns="station_id", values="pm25")[stations.index]
    dist = km(stations["lat"], stations["lon"], stations["lat"], stations["lon"])
    nb = nearby(pa, ((dist > 0) & (dist < 100)).astype(float), stations.index, "nb")

    hourly = pd.read_parquet(Path(processed) / "aqs_hourly.parquet",
                             columns=["station_id", "time_utc", "date_local", "pm25_corrected"])
    for extra in (nb, hourly_shape(hourly), out_of_state(raw_dir, stations)):
        d = d.merge(extra, on=["station_id", "date"], how="left")
    d["out_west_change"] = d["out_west_mean"] - features._shift(d, "out_west_mean", 1)
    d["out_west_minus_here"] = d["out_west_mean"] - d["pm25"]
    return d


def pick_scale(y, proba) -> np.ndarray:
    """Factors for the Good and USG+ probabilities with the best macro-F1."""
    grid = [0.5, 0.7, 1, 1.4, 2, 3, 5, 8]
    best = max(itertools.product(grid, grid), key=lambda k: evaluate.scores(
        y, (proba * [k[0], 1, k[1]]).argmax(1))["macro_f1"])
    return np.array([best[0], 1, best[1]])


def pick_cuts(y, pm25) -> np.ndarray:
    """PM2.5 cut points (Good|Moderate, Moderate|USG+) with the best macro-F1."""
    return np.array(max(itertools.product(np.arange(6, 12.5, 0.5), np.arange(15, 41, 2.5)),
                        key=lambda c: evaluate.scores(y, np.digitize(pm25, c, right=True))["macro_f1"]))


def predict(train, test, cols, years) -> dict:
    y = train["target"].astype(int).to_numpy()
    cv, w = evaluate.year_folds(years), evaluate.class_weights(y)
    model = evaluate._scaled_logistic(w).set_params(logisticregression__C=0.1)
    scale = pick_scale(y, cross_val_predict(model, train[cols], y, cv=cv, method="predict_proba"))
    proba = model.fit(train[cols], y).predict_proba(test[cols])
    return {("logistic", "most_likely"): proba.argmax(1),
            ("logistic", "tuned_cutoff"): (proba * scale).argmax(1)}


def predict_pm25(train, test, cols, years) -> np.ndarray:
    y = train["target"].astype(int).to_numpy()
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    target = np.log1p(train["pm25_next"].clip(lower=0))
    oof = np.expm1(cross_val_predict(reg, train[cols], target, cv=evaluate.year_folds(years)))
    cuts = pick_cuts(y, oof)
    return np.digitize(np.expm1(reg.fit(train[cols], target).predict(test[cols])), cuts, right=True)


def run(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.assign(year=rows["date"].dt.year, month=rows["date"].dt.month)
    out = []
    for split, (_, is_test, is_train) in evaluate.SPLITS.items():
        train, test = rows[is_train(rows["year"])].copy(), rows[is_test(rows["year"])].copy()
        clim = train.groupby(["station_id", "month"])["pm25_today"].mean().rename("clim")
        train, test = (x.join(clim, on=["station_id", "month"]) for x in (train, test))
        for x in (train, test):
            x["anom"] = x["pm25_today"] - x["clim"]
        y = test["target"].astype(int).to_numpy()
        preds = {("persistence", "today", "-"): test["class_today"].astype(int).to_numpy()}
        for name, cols in VARIANTS.items():
            print(f"  {split} {name}", flush=True)
            for (model, rule), p in predict(train, test, cols, train["year"]).items():
                preds[(name, model, rule)] = p
            if name in REGRESSION_VARIANTS:
                preds[(name, "pm25_regression", "tuned_cutoff")] = predict_pm25(
                    train, test, cols, train["year"])
        persistence = preds[("persistence", "today", "-")]
        for (name, model, rule), p in preds.items():
            row = {"split": split, "variant": name, "model": model, "rule": rule,
                   **evaluate.scores(y, p)}
            for ref, against in (("persistence", persistence), ("B", preds.get(("B", model, rule)))):
                if against is not None and name not in (ref, "persistence"):
                    ci = evaluate.paired_bootstrap(test["date"], y, against, p)
                    row[f"macro_f1_vs_{ref}_low"] = ci["macro_f1_diff_ci_low"]
                    row[f"macro_f1_vs_{ref}_high"] = ci["macro_f1_diff_ci_high"]
            out.append(row)
    return pd.DataFrame(out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--smoke", default="data/processed/task2_smoke")
    parser.add_argument("--raw", default="data/raw", help="folder with daily_88101_YYYY.zip")
    parser.add_argument("--out", default="output/task2")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = add_features(features.load(args.processed, args.smoke), args.processed, args.raw)
    table = run(features.comparable(features.build(raw)))
    table.to_csv(out / "experiments.csv", index=False)
    for split in evaluate.SPLITS:
        print(f"\n== {split}")
        print(table[table.split == split].drop(columns=["split", "n", "usg_days"])
              .sort_values("macro_f1", ascending=False)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
