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
