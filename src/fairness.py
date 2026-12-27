"""Fairness metrics (fairlearn) and the proxy-variable analysis.

Conventions:
  * Positive outcome = approved. Selection rate = approval rate.
  * Groups with missing/joint protected info ("Not available", "Joint") are
    excluded from the group comparisons, as are groups with fewer than
    MIN_GROUP_N test applicants.
  * Disparate impact ratio = lowest group approval rate / highest. Under the
    EEOC "four-fifths" rule of thumb, anything below 0.8 gets flagged.
  * Equal opportunity difference = largest gap in true positive rate (among
    applicants the lender approved, how often the model also approves).
  * Equalized odds difference = larger of the TPR gap and the FPR gap.
"""

import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, count, demographic_parity_difference,
                               demographic_parity_ratio, equalized_odds_difference,
                               false_negative_rate, false_positive_rate,
                               selection_rate, true_positive_rate)
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src import config, data, models

AUDIT_ATTRS = ["race", "ethnicity", "sex", "age_62_plus"]
EXCLUDE = {"Not available", "Joint"}
MIN_GROUP_N = 300  # test-set applicants; smaller groups are too noisy (e.g. Other minority, n=107)
DI_THRESHOLD = 0.8


def _known(sens: pd.Series) -> np.ndarray:
    """Mask of rows in comparable groups (known, non-joint, big enough)."""
    counts = sens.value_counts()
    ok_groups = [g for g, n in counts.items() if g not in EXCLUDE and n >= MIN_GROUP_N]
    return sens.isin(ok_groups).values


def group_table(y, y_pred, sens: pd.Series) -> pd.DataFrame:
    """Per-group approval rate, TPR, FPR, FNR, accuracy, count."""
    m = _known(sens)
    mf = MetricFrame(
        metrics={"n": count, "approval_rate": selection_rate, "tpr": true_positive_rate,
                 "fpr": false_positive_rate, "fnr": false_negative_rate,
                 "accuracy": accuracy_score},
        y_true=np.asarray(y)[m], y_pred=np.asarray(y_pred)[m],
        sensitive_features=sens.values[m])
    t = mf.by_group
    t["actual_approval_rate"] = pd.Series(np.asarray(y)[m]).groupby(sens.values[m]).mean()
    return t


def summary(y, y_pred, sens: pd.Series) -> dict:
    """Headline fairness numbers for one protected attribute."""
    m = _known(sens)
    y, y_pred, s = np.asarray(y)[m], np.asarray(y_pred)[m], sens.values[m]
    tpr = MetricFrame(metrics=true_positive_rate, y_true=y, y_pred=y_pred,
                      sensitive_features=s).by_group
    sel = MetricFrame(metrics=selection_rate, y_true=y, y_pred=y_pred,
                      sensitive_features=s).by_group
    denial = 1 - sel
    di = demographic_parity_ratio(y, y_pred, sensitive_features=s)
    return {
        "demographic_parity_diff": demographic_parity_difference(y, y_pred, sensitive_features=s),
        "disparate_impact_ratio": di,
        "di_flag_below_80pct": bool(di < DI_THRESHOLD),
        "equal_opportunity_diff": tpr.max() - tpr.min(),
        "equalized_odds_diff": equalized_odds_difference(y, y_pred, sensitive_features=s),
        # With ~90% approval rates the 80% rule almost never fires, so the
        # ratio of denial rates is reported too: it shows the same gap from
        # the applicants' side.
        "denial_rate_ratio": denial.max() / denial.min() if denial.min() > 0 else np.inf,
        "lowest_group": sel.idxmin(), "highest_group": sel.idxmax(),
    }


def audit(y, y_pred, protected: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary rows and per-group tables for every protected attribute."""
    rows, groups = [], []
    for attr in AUDIT_ATTRS:
        rows.append({"model": model_name, "attribute": attr,
                     **summary(y, y_pred, protected[attr])})
        g = group_table(y, y_pred, protected[attr]).reset_index(names="group")
        groups.append(g.assign(model=model_name, attribute=attr))
    return pd.DataFrame(rows), pd.concat(groups, ignore_index=True)


# ---------------------------------------------------------------------------
# Proxy analysis
# ---------------------------------------------------------------------------

def proxy_strength(df: pd.DataFrame) -> pd.DataFrame:
    """How well can each feature group predict race (Black vs. white)?

    A gradient-boosting classifier is trained to predict race from a feature
    group on the training split and scored on test (AUC). 0.5 = no information
    about race, 1.0 = race fully recoverable. High values mean the features
    can act as a proxy even though race is never an input.
    """
    tr = df[(df["split"] == "train") & df["race"].isin(["White", "Black"])]
    te = df[(df["split"] == "test") & df["race"].isin(["White", "Black"])]
    y_tr, y_te = (tr["race"] == "Black").astype(int), (te["race"] == "Black").astype(int)

    groups = {
        "Tract minority % only": ["tract_minority_population_percent"],
        "Location (county + tract stats)": config.LOCATION_FEATURES,
        "Lender": config.LENDER_FEATURES,
        "Loan and borrower features": config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES,
        "All model features": data.feature_columns(),
    }
    rows = []
    for name, cols in groups.items():
        clf = models.make_hgb(cols).fit(tr[cols], y_tr)
        rows.append({"feature_group": name, "n_features": len(cols),
                     "auc_predicting_race": roc_auc_score(y_te, clf.predict_proba(te[cols])[:, 1])})
    return pd.DataFrame(rows)


def proxy_ablation(df: pd.DataFrame, base_settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrain gradient boosting without location and/or lender features and
    compare accuracy and race fairness on test."""
    variants = {
        "All features": data.feature_columns(),
        "No location": data.feature_columns(include_location=False),
        "No lender": data.feature_columns(include_lender=False),
        "No location or lender": data.feature_columns(include_location=False, include_lender=False),
    }
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    hp = {k: v for k, v in base_settings.items() if k in ("learning_rate", "max_leaf_nodes")}
    rows, groups = [], []
    for name, cols in variants.items():
        w, model = models.tune_deny_weight(
            lambda w: models.make_hgb(cols, w, **hp), tr[cols], tr[config.TARGET].values,
            va[cols], tr[config.TARGET].mean())
        pred = model.predict(te[cols])
        perf = models.evaluate(te[config.TARGET].values, pred, model.predict_proba(te[cols])[:, 1])
        fair = summary(te[config.TARGET].values, pred, te["race"])
        rows.append({"features": name, "auc": perf["auc"], "accuracy": perf["accuracy"],
                     "balanced_accuracy": perf["balanced_accuracy"], **fair})
        g = group_table(te[config.TARGET].values, pred, te["race"]).reset_index(names="group")
        groups.append(g.assign(features=name))
    return pd.DataFrame(rows), pd.concat(groups, ignore_index=True)
