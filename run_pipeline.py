"""Run the full pipeline: python run_pipeline.py

1. download + clean HMDA      4. fairness audit + proxy analysis
2. exploratory analysis        5. mitigation + tradeoff comparison
3. baseline models

Tables go to results/*.csv (git-ignored), plots to results/*.png.
Takes about 5 minutes on a laptop; most of it is ExponentiatedGradient.
"""

import argparse

import joblib
import pandas as pd
from sklearn.metrics import roc_curve

from src import config, data, eda, fairness, mitigation, models, plots

pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 20)


def main(rebuild: bool = False) -> None:
    out = config.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)

    # 1. Download and clean
    data.download_hmda()
    df = data.load_clean(rebuild=rebuild)
    print(f"Clean table: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 2. Exploratory analysis (training split only)
    eda.run_eda(df)

    # 3. Baselines
    cols = data.feature_columns()
    base = models.train_baselines(df, cols)
    base["metrics"].round(4).to_csv(out / "baseline_metrics.csv", index=False)
    print("\nBaseline performance:")
    print(base["metrics"].round(3).to_string(index=False))

    te = df[df["split"] == "test"]
    y_te = te[config.TARGET].values
    curves, preds, scores = {}, {}, {}
    for name, model in base["models"].items():
        scores[name] = model.predict_proba(te[cols])[:, 1]
        preds[name] = model.predict(te[cols])
        fpr, tpr, _ = roc_curve(y_te, scores[name])
        auc = base["metrics"].query("model == @name and split == 'test'")["auc"].item()
        curves[name] = (fpr, tpr, auc)
    plots.roc_curves(curves, out / "baseline_roc.png")
    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(base["models"], config.MODELS_DIR / "baselines.joblib")

    # 4. Fairness audit of the baselines (test set)
    summaries, groups = [], []
    for name in base["models"]:
        s, g = fairness.audit(y_te, preds[name], te, name)
        summaries.append(s)
        groups.append(g)
    audit_summary = pd.concat(summaries, ignore_index=True)
    audit_groups = pd.concat(groups, ignore_index=True)
    audit_summary.round(4).to_csv(out / "audit_summary.csv", index=False)
    audit_groups.round(4).to_csv(out / "audit_by_group.csv", index=False)
    print("\nFairness audit (test set):")
    print(audit_summary.round(3).to_string(index=False))
    print("\nBy race:")
    print(audit_groups.query("attribute == 'race'").round(3).to_string(index=False))

    race = audit_groups.query("attribute == 'race'")
    actual = (race.drop_duplicates("group")
              .assign(model="Actual lender decisions",
                      approval_rate=lambda d: d["actual_approval_rate"], fpr=float("nan"), fnr=float("nan")))
    plots.group_rates(pd.concat([actual, race]), "model", out / "audit_baseline_by_race.png",
                      "Baseline models by race (test set)")
    plots.di_by_attribute(audit_summary, out / "audit_disparity_by_attribute.png")

    print("\nProxy analysis...")
    strength = fairness.proxy_strength(df)
    ablation, ablation_groups = fairness.proxy_ablation(df, base["settings"]["Gradient boosting"])
    strength.round(4).to_csv(out / "proxy_strength.csv", index=False)
    ablation.round(4).to_csv(out / "proxy_ablation.csv", index=False)
    plots.proxy_analysis(strength, ablation, out / "proxy_analysis.png")
    print(strength.round(3).to_string(index=False))
    print(ablation[["features", "auc", "balanced_accuracy", "demographic_parity_diff",
                    "disparate_impact_ratio", "equal_opportunity_diff",
                    "equalized_odds_diff"]].round(3).to_string(index=False))

    # 5. Mitigation (gradient boosting base, race as the mitigated attribute)
    print("\nMitigation...")
    mitigated = mitigation.run_mitigation(df, cols, base["settings"]["Gradient boosting"])
    all_models = {
        "Logistic regression": ("Baseline", preds["Logistic regression"], scores["Logistic regression"]),
        "Gradient boosting": ("Baseline", preds["Gradient boosting"], scores["Gradient boosting"]),
    }
    stage = {"Reweighing": "Pre", "ExpGrad": "In", "ThresholdOpt": "Post"}
    for name, (p, s) in mitigated.items():
        all_models[name] = (stage[name.split(" ")[0]], p, s)

    rows, mgroups = [], []
    for name, (stg, p, s) in all_models.items():
        perf = models.evaluate(y_te, p, s)
        fair = fairness.summary(y_te, p, te["race"])
        rows.append({"model": name, "stage": stg, **perf, **fair})
        g = fairness.group_table(y_te, p, te["race"]).reset_index(names="group")
        mgroups.append(g.assign(model=name))
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "mitigation_summary.csv", index=False)
    pd.concat(mgroups).round(4).to_csv(out / "mitigation_by_group.csv", index=False)
    plots.tradeoff(table, out / "tradeoff.png")
    plots.group_rates(pd.concat(mgroups), "model", out / "mitigation_by_race.png",
                      "All models by race (test set)")

    print("\nModel comparison (test set, fairness by race):")
    print(table[["model", "stage", "accuracy", "balanced_accuracy", "auc", "approval_rate",
                 "demographic_parity_diff", "disparate_impact_ratio",
                 "equal_opportunity_diff", "equalized_odds_diff"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="rebuild the cleaned table from the raw CSV")
    main(rebuild=parser.parse_args().rebuild)
