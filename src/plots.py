"""Publication-style figures for the experimentation readout."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CONTROL = "#4C78A8"
TREAT = "#F58518"
ACCENT = "#54A24B"
INK = "#1F2933"
MUTED = "#6B7280"


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D1D5DB",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "font.size": 11,
            "grid.alpha": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
            "savefig.dpi": 160,
        }
    )


def save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_retention_bars(readouts: list, path: str | Path) -> Path:
    labels = [r.metric.replace("_", "-") for r in readouts]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    c_rates = [100 * r.rate_control for r in readouts]
    t_rates = [100 * r.rate_treatment for r in readouts]
    ax.bar(x - width / 2, c_rates, width, color=CONTROL, label="gate_30 (control)")
    ax.bar(x + width / 2, t_rates, width, color=TREAT, label="gate_40 (treatment)")
    for i, r in enumerate(readouts):
        ax.text(i - width / 2, c_rates[i] + 0.4, f"{c_rates[i]:.2f}%", ha="center", va="bottom", fontsize=10)
        ax.text(i + width / 2, t_rates[i] + 0.4, f"{t_rates[i]:.2f}%", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["Day-1 retention", "Day-7 retention"])
    ax.set_ylabel("Retention rate (%)")
    ax.set_title("Cookie Cats: retention is lower when the gate moves to level 40")
    ax.legend(frameon=False)
    ax.set_ylim(0, max(c_rates + t_rates) * 1.18)
    fig.tight_layout()
    return save(fig, path)


def plot_lift_forest(rows: list[dict], path: str | Path, title: str, xlabel: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.4, 0.7 * len(rows) + 2.2))
    y = np.arange(len(rows))[::-1]
    for i, row in enumerate(rows):
        yi = y[i]
        ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=INK, lw=2)
        ax.plot(row["estimate"], yi, "o", color=TREAT if row["estimate"] < 0 else ACCENT, ms=9)
        ax.text(row["ci_high"], yi + 0.18, f"  {row['estimate']:.4f}", va="bottom", fontsize=9, color=MUTED)
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return save(fig, path)


def plot_bayesian_lift(bayes: dict, path: str | Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    sns.kdeplot(bayes["lift_draws"], ax=ax, fill=True, color=TREAT, alpha=0.45, lw=2)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.axvline(bayes["mean_lift"], color=TREAT, lw=2, label=f"posterior mean {bayes['mean_lift']:.4f}")
    ax.axvspan(bayes["cri_low"], bayes["cri_high"], color=CONTROL, alpha=0.12, label="95% credible interval")
    ax.set_xlabel("Treatment − control")
    ax.set_ylabel("Posterior density")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return save(fig, path)


def plot_power_curve(baseline: float, n_grid: np.ndarray, mdes: list[float], path: str | Path, title: str) -> Path:
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize

    analysis = NormalIndPower()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    palette = [CONTROL, TREAT, ACCENT, "#E45756"]
    for mde, color in zip(mdes, palette):
        powers = []
        for n in n_grid:
            h = abs(proportion_effectsize(baseline + mde, baseline))
            powers.append(
                analysis.solve_power(effect_size=h, nobs1=n, alpha=0.05, ratio=1.0, alternative="two-sided")
            )
        ax.plot(n_grid, powers, color=color, lw=2.2, label=f"MDE {100 * mde:.1f} pp")
    ax.axhline(0.80, color=MUTED, ls="--", lw=1, label="80% power")
    ax.set_xlabel("Users per arm")
    ax.set_ylabel("Power")
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    return save(fig, path)


def plot_sequential(path_df: pd.DataFrame, path: str | Path, title: str) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 7.2), sharex=True)
    axes[0].plot(path_df["period"], 100 * path_df["absolute_lift"], color=TREAT, lw=2.2)
    axes[0].fill_between(
        path_df["period"],
        100 * path_df["ci_low"],
        100 * path_df["ci_high"],
        color=TREAT,
        alpha=0.18,
    )
    axes[0].axhline(0, color=MUTED, ls="--", lw=1)
    axes[0].set_ylabel("Lift (percentage points)")
    axes[0].set_title(title)
    axes[1].plot(path_df["period"], path_df["p_value"], color=CONTROL, lw=2.2)
    axes[1].axhline(0.05, color="#E45756", ls="--", lw=1.2, label="p = 0.05")
    axes[1].set_ylabel("Two-sided p-value")
    axes[1].set_xlabel("Cumulative sample through date")
    axes[1].legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return save(fig, path)


def plot_peeking_simulation(sim: dict, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    vals = [100 * sim["type1_fixed_horizon"], 100 * sim["type1_daily_peek"]]
    bars = ax.bar(["Fixed horizon\n(one look)", "Daily peeking\n(stop at first p<0.05)"], vals, color=[CONTROL, TREAT])
    ax.axhline(5, color="#E45756", ls="--", lw=1.2, label="Nominal 5% Type I error")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center")
    ax.set_ylabel("False positive rate (%)")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title("Simulated A/A tests: peeking inflates Type I error")
    ax.legend(frameon=False)
    fig.tight_layout()
    return save(fig, path)


def plot_love(balance_before: pd.DataFrame, balance_after: pd.DataFrame, path: str | Path, title: str) -> Path:
    merged = balance_before.merge(balance_after, on="covariate", suffixes=("_before", "_after"))
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y = np.arange(len(merged))
    ax.scatter(merged["smd_before"].abs(), y, color=TREAT, s=70, label="Before adjustment", zorder=3)
    ax.scatter(merged["smd_after"].abs(), y, color=CONTROL, s=70, label="After adjustment", zorder=3)
    for i, row in merged.iterrows():
        ax.plot([abs(row["smd_before"]), abs(row["smd_after"])], [i, i], color="#D1D5DB", lw=1.5, zorder=1)
    ax.axvline(0.1, color=MUTED, ls="--", lw=1, label="|SMD| = 0.10")
    ax.set_yticks(y)
    ax.set_yticklabels(merged["covariate"])
    ax.set_xlabel("Absolute standardized mean difference")
    ax.set_title(title)
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    return save(fig, path)


def plot_propensity_overlap(df: pd.DataFrame, path: str | Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    bins = np.linspace(0, 1, 31)
    ax.hist(
        df.loc[df["treat"] == 0, "ps"],
        bins=bins,
        density=True,
        color=CONTROL,
        alpha=0.55,
        label="Comparison",
    )
    ax.hist(
        df.loc[df["treat"] == 1, "ps"],
        bins=bins,
        density=True,
        color=TREAT,
        alpha=0.55,
        label="NSW treated",
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Estimated propensity score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    return save(fig, path)


def plot_estimator_comparison(rows: list[dict], path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    y = np.arange(len(rows))[::-1]
    for i, row in enumerate(rows):
        yi = y[i]
        if row.get("ci_low") is not None:
            ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color=INK, lw=2)
        color = ACCENT if row["label"].startswith("Experimental") else (TREAT if row["estimate"] < 0 else CONTROL)
        ax.plot(row["estimate"], yi, "o", color=color, ms=9)
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlabel("Effect on 1978 earnings (USD)")
    ax.set_title("NSW job training: observational estimates versus the experiment")
    fig.tight_layout()
    return save(fig, path)
