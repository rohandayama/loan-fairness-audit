"""Bias mitigation, one method per stage, all built on the gradient-boosting baseline.

  * Pre-processing: reweighing (Kamiran & Calders 2012). Each (race, outcome)
    cell in the training data gets weight P(race) * P(outcome) / P(race, outcome),
    so race and outcome look independent to the learner.
  * In-processing: fairlearn ExponentiatedGradient, which retrains the model
    many times on reweighted data and returns a randomized mix of models that
    (approximately) satisfies a fairness constraint.
  * Post-processing: fairlearn ThresholdOptimizer, which keeps the trained
    model and picks a separate approval threshold for each race group.

Race is the attribute being mitigated. It is used for training weights or
thresholds but never as a model input feature. Note that ThresholdOptimizer
needs race at decision time, which an actual lender couldn't do under ECOA.
"""

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config, models

SENSITIVE = "race"


def _encode(df: pd.DataFrame, cols: list[str]):
    """Fit the HGB preprocessing once on train; return numpy matrices per split
    and the categorical mask. Lets fairlearn pass sample_weight straight to the
    classifier."""
    pipe = models.make_hgb(cols)
    pre = pipe.named_steps["pre"]
    pre.fit(df.loc[df["split"] == "train", cols])
    num, cat = models._split_cols(cols)
    mask = [False] * len(num) + [True] * len(cat)
    X = {s: pre.transform(df.loc[df["split"] == s, cols]) for s in ("train", "val", "test")}
    return X, mask


def _hgb(mask, deny_weight: float, hp: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features=mask, class_weight={0: deny_weight, 1: 1.0},
        random_state=config.SEED, max_iter=300, l2_regularization=1.0, **hp)


def reweighing_weights(sens: pd.Series, y: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"a": sens.values, "y": y})
    p_a = df["a"].map(df["a"].value_counts(normalize=True))
    p_y = df["y"].map(df["y"].value_counts(normalize=True))
    p_ay = df.groupby(["a", "y"])["y"].transform("size") / len(df)
    return (p_a * p_y / p_ay).values


def run_mitigation(df: pd.DataFrame, cols: list[str], hgb_settings: dict) -> dict:
    """Fit every mitigated model. Returns {name: (test predictions, test scores)}."""
    hp = {k: hgb_settings[k] for k in ("learning_rate", "max_leaf_nodes")}
    w_base = hgb_settings["deny_weight"]
    X, mask = _encode(df, cols)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    y = {s: p[config.TARGET].values for s, p in parts.items()}
    a = {s: p[SENSITIVE] for s, p in parts.items()}
    target_rate = y["train"].mean()
    out = {}

    # Baseline refit on the encoded matrix (same settings as Phase 3).
    base = _hgb(mask, w_base, hp).fit(X["train"], y["train"])

    # --- Pre-processing: reweighing (deny weight re-tuned, since the
    # reweighting changes how many applicants the model approves).
    rw = reweighing_weights(a["train"], y["train"])
    lo, hi, best = 1.0, 30.0, None
    for _ in range(9):
        w = np.sqrt(lo * hi)
        m = _hgb(mask, w, hp).fit(X["train"], y["train"], sample_weight=rw)
        rate = m.predict(X["val"]).mean()
        if best is None or abs(rate - target_rate) < abs(best[1] - target_rate):
            best = (m, rate)
        lo, hi = (w, hi) if rate > target_rate else (lo, w)
    rw_model = best[0]
    out["Reweighing"] = (rw_model.predict(X["test"]), rw_model.predict_proba(X["test"])[:, 1])
    print("  reweighing done")

    # --- In-processing: ExponentiatedGradient with two different constraints.
    for label, constraint in (("ExpGrad (demographic parity)", DemographicParity()),
                              ("ExpGrad (equalized odds)", EqualizedOdds())):
        eg = ExponentiatedGradient(_hgb(mask, w_base, hp), constraints=constraint,
                                   eps=0.01, max_iter=50)
        eg.fit(X["train"], y["train"], sensitive_features=a["train"].values)
        pred = eg.predict(X["test"], random_state=config.SEED)
        score = eg._pmf_predict(X["test"])[:, 1]
        out[label] = (pred, score)
        print(f"  {label} done ({len(eg.predictors_)} models in the mix)")

    # --- Post-processing: group thresholds, fit on the validation split so
    # the thresholds aren't chosen on the same data the model was trained on.
    for label, constraint in (("ThresholdOpt (demographic parity)", "demographic_parity"),
                              ("ThresholdOpt (equalized odds)", "equalized_odds")):
        to = ThresholdOptimizer(estimator=base, constraints=constraint,
                                objective="balanced_accuracy_score", prefit=True,
                                predict_method="predict_proba")
        to.fit(X["val"], y["val"], sensitive_features=a["val"].values)
        pred = to.predict(X["test"], sensitive_features=a["test"].values,
                          random_state=config.SEED)
        # ThresholdOptimizer only outputs decisions; AUC uses the base scores.
        out[label] = (pred, base.predict_proba(X["test"])[:, 1])
        print(f"  {label} done")
    return out
