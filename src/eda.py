"""Phase 2: exploratory analysis on the training split.

Only the training data is used so nothing about the validation or test sets
influences modeling choices later.
"""

import numpy as np
import pandas as pd

from src import config, data, plots

AUDIT_RACES = ["White", "Black", "Asian", "Other minority"]


def approval_table(df: pd.DataFrame, attr: str, min_n: int = 100) -> pd.DataFrame:
    """Approval rate, count, and 95% CI per group (groups under min_n dropped)."""
    g = df.groupby(attr)[config.TARGET]
    t = pd.DataFrame({"n": g.size(), "approval_rate": g.mean()})
    t = t[t["n"] >= min_n]
    t["ci95"] = 1.96 * np.sqrt(t["approval_rate"] * (1 - t["approval_rate"]) / t["n"])
    if attr == "age_group":  # keep ages in natural order
        order = ["<25", "25-34", "35-44", "45-54", "55-64", "65-74", "75+", "Not available"]
        return t.reindex([a for a in order if a in t.index])
    return t.sort_values("approval_rate", ascending=False)


def missing_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    y = df[config.TARGET]
    return pd.DataFrame({
        "all": df[cols].isna().mean(),
        "approved": df.loc[y == 1, cols].isna().mean(),
        "denied": df.loc[y == 0, cols].isna().mean(),
    })


def approval_by_race_in_bins(df: pd.DataFrame, col: str, bins, labels) -> pd.DataFrame:
    sub = df[df["race"].isin(AUDIT_RACES[:3])].copy()
    sub["bin"] = pd.cut(sub[col], bins=bins, labels=labels)
    return (sub.groupby(["bin", "race"], observed=True)[config.TARGET].mean()
            .unstack()[AUDIT_RACES[:3]])


def run_eda(df: pd.DataFrame) -> None:
    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    train = df[df["split"] == "train"]
    feats = data.feature_columns()
    numeric = [c for c in feats if pd.api.types.is_numeric_dtype(train[c])]

    # Approval rates by protected group
    tables = {a: approval_table(train, a) for a in ["race", "ethnicity", "sex", "age_group"]}
    plots.approval_by_group(tables, train[config.TARGET].mean(), out / "eda_approval_by_group.png")
    pd.concat(tables, names=["attribute", "group"]).round(4).to_csv(out / "eda_approval_by_group.csv")

    # Missing data
    miss = missing_table(train, feats)
    plots.missing_data(miss, out / "eda_missing_data.png")
    miss.round(4).to_csv(out / "eda_missing_data.csv")
    na_by_race = train.groupby("race")[numeric].apply(lambda g: g.isna().mean())

    # Feature distributions
    plots.feature_distributions(
        train, numeric, config.TARGET, out / "eda_feature_distributions.png",
        log_cols={"loan_amount", "property_value", "income", "tract_population"})
    plots.by_race_boxplots(
        train, {"income": "Income ($1000s)", "debt_to_income": "Debt-to-income (%)",
                "loan_to_value_ratio": "Loan-to-value (%)",
                "tract_minority_population_percent": "Tract minority population (%)"},
        AUDIT_RACES, out / "eda_by_race.png")

    # How much of the raw gap holds up within debt-to-income bands?
    dti = approval_by_race_in_bins(train, "debt_to_income", [0, 20, 36, 43, 50, 60, 100],
                                   ["<20", "20-36", "36-43", "43-50", "50-60", "60+"])
    plots.approval_by_race_within(dti, "Debt-to-income (%)",
                                  "Approval rate by race within DTI bands",
                                  out / "eda_approval_by_race_and_dti.png")

    print("\nApproval rate by group (train):")
    for attr, t in tables.items():
        print(f"  {attr}: " + ", ".join(f"{g} {r:.1%} (n={n:,})"
                                       for g, r, n in zip(t.index, t.approval_rate, t.n)))
    print("\nMissing share (train), features with any missing:")
    print(miss[miss["all"] > 0].round(3).to_string())
    print("\nMissing share by race for those features:")
    print(na_by_race.loc[AUDIT_RACES + ["Not available"], miss.index[miss["all"] > 0]].round(3).to_string())
    print("\nMedians by race:")
    print(train[train["race"].isin(AUDIT_RACES)].groupby("race")[
        ["income", "debt_to_income", "loan_to_value_ratio", "loan_amount",
         "tract_minority_population_percent"]].median().loc[AUDIT_RACES].round(1).to_string())
    print("\nApproval by race within DTI bands:")
    print(dti.round(3).to_string())
    print("\nLoan type mix by race (1=conventional, 2=FHA, 3=VA, 4=USDA):")
    print(pd.crosstab(train["race"], train["loan_type"], normalize="index")
          .loc[AUDIT_RACES].round(2).to_string())
