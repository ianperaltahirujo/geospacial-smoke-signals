"""Run Task 2: predict next-day AQI class per monitor and compare feature sets.

    python -m task2.run --processed data/processed --smoke data/processed/task2_smoke --out output/task2

A = monitor history, B = A + HMS smoke, scored on the same rows against persistence
(tomorrow's class = today's). About 25 minutes on an 8-core laptop.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from task1.figures import INK, MUTED, STYLE

from . import evaluate, features

MAIN_SPLIT = "test_2025"
MAIN_MODEL = "logistic"  # for the confusion and importance plots, the easiest to read


def run(rows: pd.DataFrame, out: Path) -> dict:
    year = rows["date"].dt.year
    metrics, confusions, tuning, preds = [], [], [], {}
    for split, (desc, is_test, is_train) in evaluate.SPLITS.items():
        train, test = rows[is_train(year)], rows[is_test(year)]
        y_tr, y_te = train["target"].astype(int), test["target"].astype(int)
        years_tr = year[is_train(year)]
        candidates = {("persistence", "today"): test["class_today"].astype(int)}
        for set_name, cols in features.FEATURE_SETS.items():
            for model_name, model in evaluate.models(y_tr, years_tr).items():
                print(f"  {split} {set_name} {model_name}", flush=True)
                model.fit(train[cols], y_tr)
                candidates[(model_name, set_name)] = model.predict(test[cols])
                if hasattr(model, "best_params_"):
                    tuning.append({"split": split, "feature_set": set_name, "model": model_name,
                                   "cv_macro_f1": model.best_score_,
                                   "best_params": str(model.best_params_)})
                if split == MAIN_SPLIT and (model_name, set_name) == (MAIN_MODEL, "B_monitors_hms"):
                    preds["main_model"] = model
        fusion = evaluate.late_fusion(y_tr, years_tr, features.MONITOR_FEATURES,
                                      features.SMOKE_FEATURES)
        cols = features.FEATURE_SETS["B_monitors_hms"]
        candidates[("late_fusion_stacking", "B_monitors_hms")] = fusion.fit(
            train[cols], y_tr).predict(test[cols])
        for (model_name, set_name), pred in candidates.items():
            metrics.append({"split": split, "split_description": desc, "model": model_name,
                            "feature_set": set_name, "n_train": len(train),
                            **evaluate.scores(y_te, pred)})
            cm = evaluate.confusion(y_te, pred)
            for i, actual in enumerate(features.CLASSES):
                for j, predicted in enumerate(features.CLASSES):
                    confusions.append({"split": split, "model": model_name,
                                       "feature_set": set_name, "actual": actual,
                                       "predicted": predicted, "count": int(cm[i, j])})
        preds[split] = (test, y_te, candidates)

    # Late fusion has no A version. Its base models are logistic, so compare with logistic A.
    gains = []
    for split in evaluate.SPLITS:
        test, y_te, cand = preds[split]
        pairs = [(m, cand[(m, "A_monitors")], cand[(m, "B_monitors_hms")])
                 for m, s in cand if s == "A_monitors"]
        pairs.append(("late_fusion_stacking vs logistic A", cand[("logistic", "A_monitors")],
                      cand[("late_fusion_stacking", "B_monitors_hms")]))
        for model_name, a, b in pairs:
            sa, sb = evaluate.scores(y_te, a), evaluate.scores(y_te, b)
            gains.append({"split": split, "model": model_name,
                          "macro_f1_A": sa["macro_f1"], "macro_f1_B": sb["macro_f1"],
                          "usg_recall_A": sa["usg_recall"], "usg_recall_B": sb["usg_recall"],
                          **evaluate.paired_bootstrap(test["date"], y_te, a, b)})

    test, y_te, _ = preds[MAIN_SPLIT]
    cols = features.FEATURE_SETS["B_monitors_hms"]
    imp = permutation_importance(preds["main_model"], test[cols], y_te, scoring="f1_macro",
                                 n_repeats=10, random_state=0, n_jobs=-1)
    importance = pd.DataFrame({
        "feature": cols, "source": ["HMS" if c in features.SMOKE_FEATURES else "AQS" for c in cols],
        "macro_f1_drop_mean": imp.importances_mean, "macro_f1_drop_std": imp.importances_std,
    }).sort_values("macro_f1_drop_mean", ascending=False)

    summary = rows.assign(year=year, target_class=rows["target"].map(
        dict(enumerate(features.CLASSES)))).pivot_table(
        index="year", columns="target_class", values="station_id", aggfunc="size",
        fill_value=0).reindex(columns=features.CLASSES, fill_value=0).reset_index()

    tables = {"metrics": pd.DataFrame(metrics), "integration_gain": pd.DataFrame(gains),
              "confusion": pd.DataFrame(confusions), "importance": importance,
              "tuning": pd.DataFrame(tuning), "rows_by_year": summary}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    plot_confusions(tables["confusion"], out / "confusion_test_2025.png")
    plot_importance(importance, out / "importance.png")
    plot_models(tables["metrics"], out / "models_test_2025.png")
    return tables


def plot_confusions(conf: pd.DataFrame, path: Path) -> None:
    panels = [("persistence", "today", "Persistence"),
              (MAIN_MODEL, "A_monitors", "A: monitors only"),
              (MAIN_MODEL, "B_monitors_hms", "B: monitors + HMS smoke")]
    n = len(features.CLASSES)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        for ax, (model, fset, title) in zip(axes, panels):
            part = conf[(conf.split == MAIN_SPLIT) & (conf.model == model) & (conf.feature_set == fset)]
            cm = part.pivot(index="actual", columns="predicted", values="count").reindex(
                index=features.CLASSES, columns=features.CLASSES).to_numpy()
            share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.0%}", ha="center", va="center",
                            fontsize=8, color="white" if share[i, j] > 0.6 else INK)
            ax.set(xticks=range(n), yticks=range(n), xticklabels=features.CLASSES,
                   yticklabels=features.CLASSES, xlabel="Predicted", title=title)
        axes[0].set_ylabel("Actual next-day class")
        fig.suptitle(f"Next-day AQI class, test year 2025 (A and B: {MAIN_MODEL.replace('_', ' ')} regression)", x=0.01,
                     ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path) -> None:
    part = importance.iloc[::-1]
    colors = ["#f47230" if s == "HMS" else "#257de0" for s in part["source"]]
    with plt.rc_context({**STYLE, "axes.grid.axis": "x"}):
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(part["feature"], part["macro_f1_drop_mean"], xerr=part["macro_f1_drop_std"],
                color=colors, error_kw={"ecolor": MUTED, "linewidth": 1})
        ax.set(xlabel="Drop in macro-F1 when shuffled (test 2025)",
               title=f"Permutation importance, {MAIN_MODEL.replace('_', ' ')} regression with set B\n"
                     "blue = monitor history (AQS), orange = HMS smoke")
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)


def plot_models(metrics: pd.DataFrame, path: Path) -> None:
    part = metrics[metrics.split == MAIN_SPLIT]
    base = part[part.model == "persistence"].iloc[0]
    part = part[part.model != "persistence"]
    names = list(dict.fromkeys(part["model"]))
    x = np.arange(len(names))
    with plt.rc_context({**STYLE, "axes.grid.axis": "y"}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
        for ax, metric, label in zip(axes, ("macro_f1", "usg_recall"),
                                     ("Macro-F1", "USG+ recall")):
            for offset, fset, color, name in ((-0.2, "A_monitors", "#257de0", "A: monitors only"),
                                              (0.2, "B_monitors_hms", "#f47230", "B: + HMS smoke")):
                vals = part[part.feature_set == fset].set_index("model")[metric].reindex(names)
                ax.bar(x + offset, vals, width=0.4, color=color, label=name)
            ax.axhline(base[metric], color=INK, linestyle="--", linewidth=1,
                       label="Persistence (tomorrow = today)")
            ax.set(title=label, ylim=(0, 1))
            ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
        axes[0].legend(loc="upper right", fontsize=8, frameon=False)
        fig.suptitle("Next-day AQI class by model, test year 2025 (late fusion uses B only)",
                     x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--smoke", default="data/processed/task2_smoke",
                        help="folder with the all-days smoke_exposure.parquet")
    parser.add_argument("--out", default="output/task2")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows = features.build(features.load(args.processed, args.smoke))
    rows = features.comparable(all_rows)
    dropped = len(all_rows) - len(rows)
    if rows.empty or dropped > 0.05 * len(all_rows):
        raise SystemExit(f"{dropped:,} of {len(all_rows):,} rows have no smoke status. "
                         "Run the all-days smoke join (see README, Task 2)")
    print(f"{len(rows):,} monitor-days ({dropped:,} without smoke status left out)")
    tables = run(rows, out)
    for name in ("rows_by_year", "metrics", "integration_gain", "tuning", "importance"):
        print(f"\n== {name}")
        print(tables[name].drop(columns="split_description", errors="ignore")
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
