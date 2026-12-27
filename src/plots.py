"""All figures. Each function takes data already computed elsewhere and saves a PNG."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

APPROVED_COLOR = "#2166ac"
DENIED_COLOR = "#b2182b"
GROUP_COLORS = ["#4d4d4d", "#2166ac", "#b2182b", "#1b7837", "#e08214", "#762a83", "#999999"]


def _save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def approval_by_group(tables: dict[str, pd.DataFrame], overall: float, path) -> None:
    """One panel per protected attribute: approval rate with 95% CI and counts."""
    fig, axes = plt.subplots(1, len(tables), figsize=(4.2 * len(tables), 4.2), sharey=True)
    for ax, (attr, t) in zip(axes, tables.items()):
        ax.bar(t.index, t["approval_rate"], yerr=t["ci95"], capsize=3,
               color="#4d4d4d")
        for i, (rate, n) in enumerate(zip(t["approval_rate"], t["n"])):
            ax.text(i, 0.705, f"n={n:,}", ha="center", va="bottom", rotation=90,
                    fontsize=7, color="white")
        ax.axhline(overall, color=DENIED_COLOR, ls="--", lw=1, label="overall")
        ax.set_title(attr.replace("_", " ").capitalize())
        ax.tick_params(axis="x", rotation=40)
        ax.set_ylim(0.7, 1.0)
    axes[0].set_ylabel("Approval rate")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Approval rate by group (training data, 95% CI)")
    _save(fig, path)


def missing_data(miss: pd.DataFrame, path) -> None:
    """Horizontal bars: share missing per feature, split by outcome."""
    miss = miss[(miss > 0).any(axis=1)].sort_values("all")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(miss) + 1.5))
    y = np.arange(len(miss))
    ax.barh(y - 0.2, miss["approved"] * 100, height=0.4, color=APPROVED_COLOR, label="Approved")
    ax.barh(y + 0.2, miss["denied"] * 100, height=0.4, color=DENIED_COLOR, label="Denied")
    ax.set_yticks(y, miss.index)
    ax.set_xlabel("% missing")
    ax.set_title("Missing values by outcome (features with any missing)")
    ax.legend()
    _save(fig, path)


def feature_distributions(df: pd.DataFrame, cols: list[str], target: str, path,
                          log_cols=(), clip_q=0.99) -> None:
    """Histogram of each numeric feature for approved vs denied (density)."""
    n = len(cols)
    ncols = 3
    fig, axes = plt.subplots(int(np.ceil(n / ncols)), ncols, figsize=(13, 3.2 * np.ceil(n / ncols)))
    for ax, col in zip(axes.flat, cols):
        x = df[col]
        x = x[(x > 0)] if col in log_cols else x
        hi = x.quantile(clip_q)
        x = x.clip(upper=hi)
        bins = (np.logspace(np.log10(max(x.min(), 1)), np.log10(hi), 40)
                if col in log_cols else 40)
        for val, color, label in [(1, APPROVED_COLOR, "Approved"), (0, DENIED_COLOR, "Denied")]:
            ax.hist(x[df.loc[x.index, target] == val].dropna(), bins=bins, density=True,
                    alpha=0.55, color=color, label=label)
        if col in log_cols:
            ax.set_xscale("log")
        ax.set_title(col)
        ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend()
    fig.suptitle("Feature distributions by outcome (training data, top 1% clipped)")
    _save(fig, path)


def by_race_boxplots(df: pd.DataFrame, cols: dict[str, str], races: list[str], path) -> None:
    """Box plots of key underwriting variables by race."""
    fig, axes = plt.subplots(1, len(cols), figsize=(4.3 * len(cols), 4))
    for ax, (col, label) in zip(axes, cols.items()):
        data = [df.loc[df["race"] == r, col].dropna() for r in races]
        ax.boxplot(data, labels=races, showfliers=False)
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("Underwriting variables by race (training data, outliers hidden)")
    _save(fig, path)


def approval_by_race_within(table: pd.DataFrame, xlabel: str, title: str, path) -> None:
    """Lines: approval rate by race within bins of one variable (e.g. DTI)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for color, race in zip(GROUP_COLORS, table.columns):
        ax.plot(table.index.astype(str), table[race], marker="o", color=color, label=race)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Approval rate")
    ax.set_title(title)
    ax.legend()
    ax.tick_params(axis="x", rotation=30)
    _save(fig, path)


# ---------------------------------------------------------------------------
# Phase 3-5 figures
# ---------------------------------------------------------------------------

def roc_curves(curves: dict, path) -> None:
    """curves: {name: (fpr, tpr, auc)}"""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for color, (name, (fpr, tpr, auc)) in zip(GROUP_COLORS[1:], curves.items()):
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    ax.set_xlabel("False positive rate (denials the model approves)")
    ax.set_ylabel("True positive rate (approvals the model approves)")
    ax.set_title("Baseline ROC curves (test set)")
    ax.legend(loc="lower right")
    _save(fig, path)


def group_rates(groups: pd.DataFrame, by: str, path, title: str,
                metrics=("approval_rate", "fpr", "fnr")) -> None:
    """Grouped bars of per-group metrics; one panel per metric, one bar per group,
    bars clustered by `by` (model or feature set)."""
    labels = {"approval_rate": "Approval rate", "fpr": "False positive rate\n(denied by lender, approved by model)",
              "fnr": "False negative rate\n(approved by lender, denied by model)",
              "actual_approval_rate": "Actual approval rate"}
    keys = list(dict.fromkeys(groups[by]))
    grp = list(dict.fromkeys(groups["group"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 4.3))
    width = 0.8 / len(grp)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        for j, (g, color) in enumerate(zip(grp, GROUP_COLORS[1:])):
            vals = [groups.loc[(groups[by] == k) & (groups["group"] == g), metric].squeeze()
                    for k in keys]
            ax.bar(np.arange(len(keys)) + (j - (len(grp) - 1) / 2) * width, vals,
                   width=width, color=color, label=g)
        ax.set_xticks(np.arange(len(keys)), keys, rotation=25, ha="right", fontsize=8)
        ax.set_title(labels.get(metric, metric), fontsize=10)
    handles, labs = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="upper right", fontsize=8, title="Race")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def di_by_attribute(summary: pd.DataFrame, path) -> None:
    """Disparate impact ratio per protected attribute and model, with the 0.8 line."""
    attrs = list(dict.fromkeys(summary["attribute"]))
    mods = list(dict.fromkeys(summary["model"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.8 / len(mods)
    for ax, (col, label, line) in zip(axes, [
            ("disparate_impact_ratio", "Disparate impact ratio (approval, lowest / highest)", 0.8),
            ("denial_rate_ratio", "Denial rate ratio (highest / lowest)", None)]):
        for j, (m, color) in enumerate(zip(mods, GROUP_COLORS[1:])):
            vals = [summary.loc[(summary["model"] == m) & (summary["attribute"] == a), col].squeeze()
                    for a in attrs]
            ax.bar(np.arange(len(attrs)) + (j - (len(mods) - 1) / 2) * width, vals,
                   width=width, color=color, label=m)
        if line:
            ax.axhline(line, color=DENIED_COLOR, ls="--", lw=1, label="80% rule")
            ax.set_ylim(0.6, 1.02)
        ax.set_xticks(np.arange(len(attrs)), [a.replace("_", " ") for a in attrs])
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Disparity by protected attribute (test set)")
    _save(fig, path)


def proxy_analysis(strength: pd.DataFrame, ablation: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.barh(strength["feature_group"], strength["auc_predicting_race"], color="#4d4d4d")
    ax.axvline(0.5, color="#999999", ls="--", lw=1)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUC predicting race (Black vs. white), test set")
    ax.set_title("How much each feature group reveals about race")
    for i, v in enumerate(strength["auc_predicting_race"]):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8)

    ax = axes[1]
    for color, (_, r) in zip(GROUP_COLORS[1:], ablation.iterrows()):
        ax.scatter(r["demographic_parity_diff"], r["auc"], s=60, color=color, label=r["features"])
    ax.set_xlabel("Demographic parity difference by race (lower = fairer)")
    ax.set_ylabel("AUC (approval prediction)")
    ax.set_title("Gradient boosting with feature groups removed")
    ax.legend(fontsize=8)
    _save(fig, path)


def tradeoff(table: pd.DataFrame, path) -> None:
    """Fairness vs. balanced accuracy for every model, two fairness metrics."""
    markers = {"Baseline": "o", "Pre": "s", "In": "^", "Post": "D"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (col, label) in zip(axes, [("demographic_parity_diff", "Demographic parity difference (race)"),
                                       ("equalized_odds_diff", "Equalized odds difference (race)")]):
        for color, (_, r) in zip(GROUP_COLORS + GROUP_COLORS, table.iterrows()):
            ax.scatter(r[col], r["balanced_accuracy"], s=70, color=color,
                       marker=markers.get(r["stage"], "o"),
                       label=f"{r['model']} ({r['approval_rate']:.0%} approved)")
        ax.set_xlabel(f"{label}, lower = fairer")
        ax.set_ylabel("Balanced accuracy (test)")
        ax.grid(alpha=0.3)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Fairness vs. accuracy (circle = baseline, square = pre-, triangle = in-, diamond = post-processing)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
