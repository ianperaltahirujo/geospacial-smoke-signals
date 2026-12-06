from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

LABELS = [0, 1, 2]
USG = 2

SPLITS = {  # name -> (description, test rows, train rows)
    "test_2025": ("train 2022-2024, test 2025 (time order kept)",
                  lambda y: y == 2025, lambda y: y <= 2024),
    # 2023 has most USG+ days. Testing on it breaks time order, so it is only a check.
    "test_2023": ("train 2022, 2024, 2025, test 2023 (sensitivity, not time ordered)",
                  lambda y: y == 2023, lambda y: y != 2023),
}


def class_weights(y) -> dict:
    """Square root of inverse class frequency. With "balanced" weights, under 5% of
    USG+ alerts were right. With no weights, the models almost never flagged USG+."""
    counts = pd.Series(np.asarray(y, int)).value_counts()
    return {int(c): float(np.sqrt(counts.max() / n)) for c, n in counts.items()}


def year_folds(years) -> PredefinedSplit:
    """One fold per training year, so one smoke event never sits on both sides."""
    return PredefinedSplit(pd.factorize(np.asarray(years))[0])


class BalancedBagging(ClassifierMixin, BaseEstimator):
    """Bagging for imbalance (MCS lecture): each model sees every class at the size of
    the smallest one, drawn with replacement. Probabilities are averaged."""

    def __init__(self, n_estimators=25, random_state=0):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        y = np.asarray(y, int)
        self.classes_ = np.unique(y)
        rows = [np.flatnonzero(y == c) for c in self.classes_]
        size = min(len(r) for r in rows)
        self.models_ = []
        for i in range(self.n_estimators):
            take = np.concatenate([rng.choice(r, size, replace=True) for r in rows])
            self.models_.append(HistGradientBoostingClassifier(
                max_iter=100, random_state=i).fit(X.iloc[take], y[take]))
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _scaled_logistic(weights, cols=None):
    steps = [ColumnTransformer([("keep", "passthrough", cols)])] if cols else []
    return make_pipeline(*steps, SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight=weights))


def models(y_train, years) -> dict:
    """Hyperparameters and class weights are picked by macro-F1 over the year folds."""
    sqrt = class_weights(y_train)
    weights = [None, sqrt, "balanced"]

    def tuned(model, grid):
        return GridSearchCV(model, grid, scoring="f1_macro", cv=year_folds(years), n_jobs=-1)

    impute = SimpleImputer(strategy="median")
    return {
        "logistic": tuned(_scaled_logistic(None), {
            "logisticregression__C": [0.1, 1, 10],
            "logisticregression__class_weight": weights}),
        "random_forest": tuned(make_pipeline(impute, RandomForestClassifier(
            n_estimators=300, random_state=0)), {
            "randomforestclassifier__min_samples_leaf": [5, 50],
            "randomforestclassifier__class_weight": [sqrt, "balanced_subsample"]}),
        "balanced_bagging": BalancedBagging(),
        "adaboost": tuned(make_pipeline(impute, AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=2), random_state=0)), {
            "adaboostclassifier__n_estimators": [100, 300],
            "adaboostclassifier__learning_rate": [0.1, 0.5],
            "adaboostclassifier__estimator__class_weight": [None, sqrt]}),
        "gradient_boosting": tuned(HistGradientBoostingClassifier(
            max_iter=300, random_state=0), {
            "learning_rate": [0.03, 0.1], "max_leaf_nodes": [15, 31],
            "class_weight": weights}),
        "soft_voting": VotingClassifier([
            ("logistic", _scaled_logistic(sqrt)),
            ("forest", make_pipeline(impute, RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20, class_weight=sqrt, random_state=0))),
            ("boosting", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, class_weight=sqrt, random_state=0)),
        ], voting="soft", n_jobs=-1),
    }


def late_fusion(y_train, years, monitor_cols, smoke_cols) -> StackingClassifier:
    """Late fusion (multimodal lecture): one model per source, and a logistic
    meta-classifier on their out-of-fold probabilities over the year folds."""
    sqrt = class_weights(y_train)
    return StackingClassifier(
        [("aqs", _scaled_logistic(sqrt, monitor_cols)),
         ("hms", _scaled_logistic(sqrt, smoke_cols))],
        final_estimator=LogisticRegression(max_iter=3000, class_weight=sqrt),
        cv=year_folds(years), stack_method="predict_proba", n_jobs=-1)


def scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return {
        "n": len(y_true),
        "usg_days": int((y_true == USG).sum()),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "accuracy": float((y_true == y_pred).mean()),
        "usg_recall": recall_score(y_true, y_pred, labels=[USG], average="macro", zero_division=0),
        "usg_precision": precision_score(y_true, y_pred, labels=[USG], average="macro",
                                         zero_division=0),
    }


def paired_bootstrap(dates, y, pred_a, pred_b, reps=1000, seed=0) -> dict:
    """B minus A for macro-F1 and USG+ recall, resampling whole test dates so days
    with many monitors under the same plume are not counted as independent."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = (np.asarray(v, int) for v in (y, pred_a, pred_b))
    _, inv = np.unique(np.asarray(dates), return_inverse=True)
    n, k = inv.max() + 1, len(LABELS)
    # A resample's confusion matrix is the per-date matrices weighted by draw counts.
    weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(reps)])
    per_date = {p: np.bincount((inv * k + y) * k + pred, minlength=n * k * k).reshape(n, k, k)
                for p, pred in (("a", pred_a), ("b", pred_b))}
    sa, sb = (_from_confusion(np.einsum("rd,dij->rij", weights, per_date[p])) for p in "ab")
    out = {}
    for key in ("macro_f1", "usg_recall"):
        lo, hi = np.percentile(sb[key] - sa[key], [2.5, 97.5])
        out[f"{key}_diff_ci_low"], out[f"{key}_diff_ci_high"] = lo, hi
    return out


def _from_confusion(cm) -> dict:
    """Macro-F1 and USG+ recall per confusion matrix, 0 where a class is empty."""
    tp = np.diagonal(cm, axis1=1, axis2=2)
    actual, predicted = cm.sum(axis=2), cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * tp / (actual + predicted))
        usg_recall = np.nan_to_num(tp[:, USG] / actual[:, USG])
    return {"macro_f1": f1.mean(axis=1), "usg_recall": usg_recall}


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(np.asarray(y_true, int), np.asarray(y_pred, int), labels=LABELS)
