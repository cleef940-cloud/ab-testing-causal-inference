"""Frequentist, Bayesian, power, SRM, and sequential helpers for binary A/B tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_effectsize,
    proportions_ztest,
)


@dataclass
class ProportionReadout:
    metric: str
    n_control: int
    n_treatment: int
    successes_control: int
    successes_treatment: int
    rate_control: float
    rate_treatment: float
    absolute_lift: float
    relative_lift: float
    z_stat: float
    p_value: float
    ci_low: float
    ci_high: float
    cohens_h: float


def sample_ratio_mismatch(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.5,
) -> dict:
    """Chi-square SRM test against the planned assignment ratio."""
    n = n_control + n_treatment
    expected = np.array(
        [n * (1.0 - expected_treatment_share), n * expected_treatment_share],
        dtype=float,
    )
    observed = np.array([n_control, n_treatment], dtype=float)
    stat, p_value = stats.chisquare(observed, expected)
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "observed_treatment_share": n_treatment / n,
        "expected_treatment_share": expected_treatment_share,
        "chi2": float(stat),
        "p_value": float(p_value),
        "srm_flag_001": bool(p_value < 0.001),
        "srm_flag_05": bool(p_value < 0.05),
    }


def two_proportion_readout(
    control: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    metric: str,
    alpha: float = 0.05,
) -> ProportionReadout:
    c = np.asarray(control).astype(int)
    t = np.asarray(treatment).astype(int)
    sc, st = int(c.sum()), int(t.sum())
    nc, nt = int(c.size), int(t.size)
    rc, rt = sc / nc, st / nt
    z_stat, p_value = proportions_ztest([st, sc], [nt, nc], alternative="two-sided")
    ci_low, ci_high = confint_proportions_2indep(
        st, nt, sc, nc, method="wald", compare="diff", alpha=alpha
    )
    return ProportionReadout(
        metric=metric,
        n_control=nc,
        n_treatment=nt,
        successes_control=sc,
        successes_treatment=st,
        rate_control=rc,
        rate_treatment=rt,
        absolute_lift=rt - rc,
        relative_lift=(rt - rc) / rc if rc else np.nan,
        z_stat=float(z_stat),
        p_value=float(p_value),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        cohens_h=float(proportion_effectsize(rt, rc)),
    )


def power_two_proportions(
    baseline: float,
    mde_absolute: float,
    n_per_arm: int | None = None,
    alpha: float = 0.05,
    power: float = 0.80,
    alternative: str = "two-sided",
) -> dict:
    """Sample size or achieved power for a two-proportion test."""
    p2 = baseline + mde_absolute
    if not (0 < baseline < 1 and 0 < p2 < 1):
        raise ValueError("baseline and baseline+MDE must lie in (0, 1)")
    h = abs(proportion_effectsize(p2, baseline))
    analysis = NormalIndPower()
    result = {
        "baseline": baseline,
        "mde_absolute": mde_absolute,
        "p_treatment": p2,
        "cohens_h": float(h),
        "alpha": alpha,
        "target_power": power,
    }
    if n_per_arm is None:
        n = analysis.solve_power(
            effect_size=h, alpha=alpha, power=power, ratio=1.0, alternative=alternative
        )
        result["n_per_arm"] = float(n)
        result["n_total"] = float(2 * n)
    else:
        achieved = analysis.solve_power(
            effect_size=h,
            nobs1=n_per_arm,
            alpha=alpha,
            ratio=1.0,
            alternative=alternative,
        )
        result["n_per_arm"] = int(n_per_arm)
        result["achieved_power"] = float(achieved)
    return result


def detectable_mde(
    baseline: float,
    n_per_arm: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    """Smallest absolute lift detectable at the planned power, searching a grid."""
    analysis = NormalIndPower()
    h = analysis.solve_power(
        nobs1=n_per_arm, alpha=alpha, power=power, ratio=1.0, alternative="two-sided"
    )
    # Convert Cohen's h back to a rate difference by scanning downward and upward.
    candidates = []
    for direction in (-1.0, 1.0):
        for delta in np.linspace(0.0005, 0.08, 400):
            p2 = baseline + direction * delta
            if 0 < p2 < 1 and abs(proportion_effectsize(p2, baseline)) >= h:
                candidates.append(direction * delta)
                break
    mde = min(candidates, key=abs) if candidates else np.nan
    return {
        "baseline": baseline,
        "n_per_arm": n_per_arm,
        "cohens_h": float(h),
        "mde_absolute": float(mde),
        "alpha": alpha,
        "power": power,
    }


def bayesian_proportion_readout(
    control: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    metric: str,
    draws: int = 200_000,
    seed: int = 42,
    prior_a: float = 1.0,
    prior_b: float = 1.0,
) -> dict:
    """Beta-Binomial readout with a uniform Beta(1,1) prior by default."""
    c = np.asarray(control).astype(int)
    t = np.asarray(treatment).astype(int)
    rng = np.random.default_rng(seed)
    post_c = rng.beta(prior_a + c.sum(), prior_b + c.size - c.sum(), size=draws)
    post_t = rng.beta(prior_a + t.sum(), prior_b + t.size - t.sum(), size=draws)
    lift = post_t - post_c
    return {
        "metric": metric,
        "prior": f"Beta({prior_a:g}, {prior_b:g})",
        "draws": draws,
        "post_mean_control": float(post_c.mean()),
        "post_mean_treatment": float(post_t.mean()),
        "mean_lift": float(lift.mean()),
        "cri_low": float(np.quantile(lift, 0.025)),
        "cri_high": float(np.quantile(lift, 0.975)),
        "prob_treatment_better": float((lift > 0).mean()),
        "prob_treatment_worse": float((lift < 0).mean()),
        "expected_loss_choose_treatment": float(np.maximum(post_c - post_t, 0).mean()),
        "expected_loss_choose_control": float(np.maximum(post_t - post_c, 0).mean()),
        "lift_draws": lift,
        "post_control": post_c,
        "post_treatment": post_t,
    }


def sequential_proportion_path(
    df: pd.DataFrame,
    time_col: str,
    group_col: str,
    outcome_col: str,
    control_label: str,
    treatment_label: str,
    freq: str = "D",
) -> pd.DataFrame:
    """Cumulative two-proportion tests as data arrive."""
    work = df[[time_col, group_col, outcome_col]].copy()
    work[time_col] = pd.to_datetime(work[time_col])
    work = work.sort_values(time_col)
    work["period"] = work[time_col].dt.to_period(freq).dt.to_timestamp()
    rows = []
    for period, _ in work.groupby("period", sort=True):
        cum = work.loc[work["period"] <= period]
        control = cum.loc[cum[group_col] == control_label, outcome_col]
        treatment = cum.loc[cum[group_col] == treatment_label, outcome_col]
        if control.empty or treatment.empty:
            continue
        readout = two_proportion_readout(control, treatment, metric=outcome_col)
        rows.append(
            {
                "period": period,
                "n_control": readout.n_control,
                "n_treatment": readout.n_treatment,
                "rate_control": readout.rate_control,
                "rate_treatment": readout.rate_treatment,
                "absolute_lift": readout.absolute_lift,
                "ci_low": readout.ci_low,
                "ci_high": readout.ci_high,
                "p_value": readout.p_value,
                "significant_05": readout.p_value < 0.05,
            }
        )
    return pd.DataFrame(rows)


def peeking_type1_simulation(
    n_sims: int = 2000,
    days: int = 14,
    n_per_day_per_arm: int = 2000,
    baseline: float = 0.12,
    alpha: float = 0.05,
    seed: int = 7,
) -> dict:
    """A/A simulation: daily peeking versus a single end-of-test look.

    Outcomes are simulated under the null. This is not experimental data.
    """
    rng = np.random.default_rng(seed)
    peek_hits = 0
    fixed_hits = 0
    first_hit_day = []
    for _ in range(n_sims):
        control = rng.binomial(1, baseline, size=days * n_per_day_per_arm)
        treatment = rng.binomial(1, baseline, size=days * n_per_day_per_arm)
        peeked = False
        for day in range(1, days + 1):
            n = day * n_per_day_per_arm
            c = control[:n]
            t = treatment[:n]
            _, p_value = proportions_ztest([t.sum(), c.sum()], [n, n])
            if p_value < alpha:
                peek_hits += 1
                first_hit_day.append(day)
                peeked = True
                break
        if not peeked:
            first_hit_day.append(np.nan)
        _, p_end = proportions_ztest(
            [treatment.sum(), control.sum()],
            [treatment.size, control.size],
        )
        if p_end < alpha:
            fixed_hits += 1
    return {
        "n_sims": n_sims,
        "days": days,
        "n_per_day_per_arm": n_per_day_per_arm,
        "baseline": baseline,
        "alpha": alpha,
        "type1_daily_peek": peek_hits / n_sims,
        "type1_fixed_horizon": fixed_hits / n_sims,
        "first_hit_day": np.array(first_hit_day, dtype=float),
        "note": "Simulated A/A data under the null; not a real experiment.",
    }
