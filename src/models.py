"""Baseline models: logistic regression and histogram gradient boosting.

Operating point: approvals are ~91% of the data, so a plain 0.5 cutoff on
P(approve) would approve nearly everyone. Each model is trained with a
weight on the denied class, tuned on the validation set so the model approves
about the same share of applicants the lenders actually approved. That keeps
every model (including the mitigated ones, which reuse the same weight) at a
comparable approval rate, and it lives inside the fitted model, so fairlearn
wrappers that call .predict() inherit it.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src import config

LOG_COLS = {"loan_amount", "property_value", "income", "tract_population",
            "ffiec_msa_md_median_family_income"}


def _split_cols(cols: list[str]) -> tuple[list[str], list[str]]:
    cat = [c for c in cols if c in set(config.CATEGORICAL_FEATURES
                                       + config.LENDER_FEATURES
                                       + config.LOCATION_CATEGORICAL)]
    return [c for c in cols if c not in cat], cat


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_logreg(cols: list[str], C: float = 1.0, deny_weight: float = 1.0) -> Pipeline:
    """Median-impute (+ missing flags), log skewed amounts, scale, one-hot categoricals."""
    num, cat = _split_cols(cols)
    log_cols = [c for c in num if c in LOG_COLS]
    lin_cols = [c for c in num if c not in LOG_COLS]
    numeric = lambda: Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                ("scale", StandardScaler())])
    pre = ColumnTransformer([
        ("log", Pipeline([("log", FunctionTransformer(_signed_log)), ("num", numeric())]), log_cols),
        ("num", numeric(), lin_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat),
    ])
    clf = LogisticRegression(C=C, max_iter=3000, class_weight={0: deny_weight, 1: 1.0})
    return Pipeline([("pre", pre), ("clf", clf)])


def make_hgb(cols: list[str], deny_weight: float = 1.0, **params) -> Pipeline:
    """Gradient boosting with native categorical support and native NaN handling."""
    num, cat = _split_cols(cols)
    pre = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cat),
    ])
    is_cat = [False] * len(num) + [True] * len(cat)
    clf = HistGradientBoostingClassifier(
        categorical_features=is_cat, class_weight={0: deny_weight, 1: 1.0},
        random_state=config.SEED, **{"max_iter": 300, "learning_rate": 0.05,
                                     "max_leaf_nodes": 31, "l2_regularization": 1.0, **params})
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(y_true, y_pred, y_score=None) -> dict:
    """Standard metrics. 'Positive' = approved. Denial recall = share of actual
    denials the model also denies."""
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "denial_recall": recall_score(y_true, y_pred, pos_label=0),
        "approval_rate": float(np.mean(y_pred)),
    }
    out["auc"] = roc_auc_score(y_true, y_score) if y_score is not None else np.nan
    return out


def tune_deny_weight(make, X_tr, y_tr, X_val, target_rate: float,
                     lo: float = 1.0, hi: float = 30.0, iters: int = 9,
                     sample_weight=None) -> tuple[float, object]:
    """Binary search for the denied-class weight that makes the validation
    approval rate match `target_rate`. Returns (weight, fitted model)."""
    best = None
    for _ in range(iters):
        w = np.sqrt(lo * hi)  # search on a log scale
        model = make(w)
        model.fit(X_tr, y_tr, clf__sample_weight=sample_weight)
        rate = model.predict(X_val).mean()
        if best is None or abs(rate - target_rate) < abs(best[2] - target_rate):
            best = (w, model, rate)
        if rate > target_rate:
            lo = w  # still approving too many -> weight denials more
        else:
            hi = w
    return best[0], best[1]


def train_baselines(df: pd.DataFrame, cols: list[str], verbose: bool = True) -> dict:
    """Tune and fit both baselines on train, choosing settings on validation.

    Returns a dict with the fitted models, chosen settings, and metrics on
    validation and test.
    """
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    X_tr, y_tr = tr[cols], tr[config.TARGET].values
    X_va, y_va = va[cols], va[config.TARGET].values
    X_te, y_te = te[cols], te[config.TARGET].values
    target_rate = y_tr.mean()

    # Hyperparameters chosen by validation AUC (unweighted fits, fast).
    best_C = max([0.01, 0.1, 1.0],
                 key=lambda C: roc_auc_score(y_va, make_logreg(cols, C).fit(X_tr, y_tr)
                                             .predict_proba(X_va)[:, 1]))
    grid = [{"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (15, 31, 63)]
    best_hgb = max(grid, key=lambda p: roc_auc_score(
        y_va, make_hgb(cols, **p).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]))

    out = {"cols": cols, "target_rate": target_rate, "models": {}, "settings": {}, "metrics": []}
    makers = {
        "Logistic regression": lambda w: make_logreg(cols, best_C, w),
        "Gradient boosting": lambda w: make_hgb(cols, w, **best_hgb),
    }
    for name, make in makers.items():
        w, model = tune_deny_weight(make, X_tr, y_tr, X_va, target_rate)
        out["models"][name] = model
        out["settings"][name] = {"deny_weight": w, "make": make}
        for split, X, y in (("val", X_va, y_va), ("test", X_te, y_te)):
            m = evaluate(y, model.predict(X), model.predict_proba(X)[:, 1])
            out["metrics"].append({"model": name, "split": split, **m})

    out["settings"]["Logistic regression"]["C"] = best_C
    out["settings"]["Gradient boosting"].update(best_hgb)
    out["metrics"] = pd.DataFrame(out["metrics"])
    if verbose:
        print(f"\nChosen: logistic C={best_C}, gradient boosting {best_hgb}")
        print("Denied-class weights: " + ", ".join(
            f"{k} {v['deny_weight']:.2f}" for k, v in out["settings"].items()))
    return out
