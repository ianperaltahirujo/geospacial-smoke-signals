import numpy as np
import pandas as pd

from task2 import evaluate, experiments, features


def frame(rows):
    d = pd.DataFrame(rows, columns=["station_id", "date", "pm25", "aqi_category", "density",
                                    "hours_with_main", "main_edge_km", "any_edge_km"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def test_to_class_merges_usg_and_worse():
    got = features.to_class(pd.Series(["Good", "Moderate", "Unhealthy for Sensitive Groups",
                                       "Very Unhealthy", None]))
    assert got.tolist()[:4] == [0, 1, 2, 2] and pd.isna(got.iloc[4])


def test_target_is_next_calendar_day_and_gaps_stay_missing():
    d = frame([
        ("s1", "2023-06-01", 5.0, "Good", "None", 0, np.nan, np.nan),
        ("s1", "2023-06-02", 20.0, "Moderate", "Heavy", 6, -30.0, -40.0),
        ("s1", "2023-06-03", 60.0, "Unhealthy for Sensitive Groups", "Heavy", 6, -10.0, -10.0),
        # 06-04 missing: 06-03 has no target, 06-05 has no lag1.
        ("s1", "2023-06-05", 8.0, "Good", None, None, None, None),
        ("s1", "2023-06-06", 7.0, "Good", "Light", 0, np.nan, 80.0),
    ])
    rows = features.build(d)
    rows.index = rows["date"].dt.strftime("%m-%d")
    assert rows.index.tolist() == ["06-01", "06-02", "06-05"]
    assert rows["target"].tolist() == [1, 2, 0]
    assert rows.loc["06-02", "pm25_lag1"] == 5.0 and rows.loc["06-02", "pm25_change"] == 15.0
    assert pd.isna(rows.loc["06-05", "pm25_lag1"])
    assert rows.loc["06-02", "density_today"] == 3 and rows.loc["06-02", "density_lag1"] == 0
    # Known day without a plume -> capped distance. Unknown day stays missing.
    assert rows.loc["06-01", "main_edge_km"] == features.EDGE_CAP_KM
    assert pd.isna(rows.loc["06-05", "main_edge_km"])
    assert len(features.comparable(rows)) == 2


def test_class_weights_are_sqrt_inverse_frequency():
    w = evaluate.class_weights([0] * 100 + [1] * 25 + [2] * 4)
    assert w == {0: 1.0, 1: 2.0, 2: 5.0}


def test_scores_and_bootstrap_on_identical_predictions():
    y = np.array([0, 1, 2, 2])
    s = evaluate.scores(y, y)
    assert s["macro_f1"] == 1 and s["usg_recall"] == 1 and s["usg_days"] == 2
    ci = evaluate.paired_bootstrap(["a", "a", "b", "b"], y, y, y, reps=20)
    assert all(v == 0 for v in ci.values())


def test_bootstrap_matches_scoring_each_resample():
    rng = np.random.default_rng(3)
    dates = rng.integers(0, 15, 200)  # some dates have no USG+ or no rows of a class
    y, a, b = (rng.choice(3, 200, p=[0.6, 0.35, 0.05]) for _ in range(3))
    draws = np.random.default_rng(0)
    uniq = np.unique(dates)
    diffs = {"macro_f1": [], "usg_recall": []}
    for _ in range(50):
        idx = np.concatenate([np.flatnonzero(dates == uniq[i])
                              for i in draws.integers(0, len(uniq), len(uniq))])
        sa, sb = evaluate.scores(y[idx], a[idx]), evaluate.scores(y[idx], b[idx])
        for key in diffs:
            diffs[key].append(sb[key] - sa[key])
    ci = evaluate.paired_bootstrap(dates, y, a, b, reps=50)
    for key, values in diffs.items():
        assert np.allclose([ci[f"{key}_diff_ci_low"], ci[f"{key}_diff_ci_high"]],
                           np.percentile(values, [2.5, 97.5]))


def test_hourly_shape_uses_local_standard_time():
    # 23:00 UTC on 06-01 is 18:00 local. 03:00 UTC on 06-02 is 22:00 local on 06-01.
    utc = pd.to_datetime(["2023-06-01 12:00", "2023-06-01 23:00", "2023-06-02 03:00"], utc=True)
    h = pd.DataFrame({"station_id": "s1", "time_utc": utc, "date_local": "2023-06-01",
                      "pm25_corrected": [4.0, 10.0, 20.0]})
    got = experiments.hourly_shape(h).iloc[0]
    assert (got["eve"], got["last3"], got["hmax"]) == (15.0, 20.0, 20.0)
    assert got["eve_minus_morn"] == 11.0  # 12:00 UTC is 07:00 local, a morning hour


def test_nearby_mean_and_max_skip_missing_sites():
    values = pd.DataFrame([[1.0, np.nan, 5.0]], index=pd.to_datetime(["2023-06-01"]))
    mask = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])  # all sites near s1, none near s2
    got = experiments.nearby(values, mask, ["s1", "s2"], "x").set_index("station_id")
    assert got.loc["s1", "x_mean"] == 3.0 and got.loc["s1", "x_max"] == 5.0
    assert pd.isna(got.loc["s2", "x_mean"]) and pd.isna(got.loc["s2", "x_max"])


def toy(n=300, seed=0):
    """Three classes, 10% minority, with features that separate them and some NaNs."""
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1])
    X = pd.DataFrame({c: y + rng.normal(0, 0.5, n) for c in features.FEATURE_SETS["B_monitors_hms"]})
    X.iloc[::17, 0] = np.nan
    years = np.repeat([2022, 2023, 2024], n // 3)
    return X, pd.Series(y), years


def test_year_folds_hold_out_whole_years():
    folds = list(evaluate.year_folds([2022, 2022, 2023, 2024, 2024]).split())
    assert [test.tolist() for _, test in folds] == [[0, 1], [2], [3, 4]]


def test_balanced_bagging_sees_every_class_equally():
    X, y, _ = toy()
    bag = evaluate.BalancedBagging(n_estimators=3).fit(X, y)
    assert bag.predict_proba(X).shape == (len(y), 3)
    assert (bag.predict(X) == y).mean() > 0.8


def test_every_model_and_late_fusion_fit_on_year_folds():
    X, y, years = toy()
    for name, model in evaluate.models(y, years).items():
        assert (model.fit(X, y).predict(X) == y).mean() > 0.8, name
    fusion = evaluate.late_fusion(y, years, features.MONITOR_FEATURES, features.SMOKE_FEATURES)
    assert (fusion.fit(X, y).predict(X) == y).mean() > 0.8
