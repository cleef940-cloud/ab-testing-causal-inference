"""Observational causal estimators and experiment diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.neighbors import NearestNeighbors


COVARIATES = ["age", "educ", "black", "hisp", "married", "nodegree", "re74", "re75"]


def add_lalonde_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["age2"] = out["age"] ** 2
    out["educ2"] = out["educ"] ** 2
    out["u74"] = (out["re74"] == 0).astype(float)
    out["u75"] = (out["re75"] == 0).astype(float)
    return out


PS_FEATURES = COVARIATES + ["age2", "educ2", "u74", "u75"]


def standardized_mean_difference(
    df: pd.DataFrame,
    column: str,
    treat_col: str = "treat",
    weights: pd.Series | np.ndarray | None = None,
) -> float:
    treated = df[treat_col] == 1
    control = df[treat_col] == 0
    x_t = df.loc[treated, column].to_numpy(dtype=float)
    x_c = df.loc[control, column].to_numpy(dtype=float)
    if weights is None:
        mean_t, mean_c = x_t.mean(), x_c.mean()
        var_t, var_c = x_t.var(ddof=1), x_c.var(ddof=1)
    else:
        w = np.asarray(weights, dtype=float)
        w_t, w_c = w[treated.to_numpy()], w[control.to_numpy()]
        mean_t = np.average(x_t, weights=w_t)
        mean_c = np.average(x_c, weights=w_c)
        var_t = np.average((x_t - mean_t) ** 2, weights=w_t)
        var_c = np.average((x_c - mean_c) ** 2, weights=w_c)
    pooled = np.sqrt((var_t + var_c) / 2.0)
    if pooled == 0:
        return 0.0
    return float((mean_t - mean_c) / pooled)


def balance_table(
    df: pd.DataFrame,
    covariates: list[str] | None = None,
    weights: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    covariates = covariates or COVARIATES
    rows = []
    treated = df["treat"] == 1
    control = df["treat"] == 0
    w = None if weights is None else np.asarray(weights, dtype=float)
    for col in covariates:
        if w is None:
            mean_t = df.loc[treated, col].mean()
            mean_c = df.loc[control, col].mean()
        else:
            mean_t = np.average(df.loc[treated, col], weights=w[treated.to_numpy()])
            mean_c = np.average(df.loc[control, col], weights=w[control.to_numpy()])
        rows.append(
            {
                "covariate": col,
                "mean_treated": float(mean_t),
                "mean_control": float(mean_c),
                "smd": standardized_mean_difference(df, col, weights=weights),
            }
        )
    return pd.DataFrame(rows)


def estimate_propensity(df: pd.DataFrame, features: list[str] | None = None) -> tuple[pd.DataFrame, object]:
    """Logistic propensity score. Returns the frame with `ps` and the fitted model."""
    features = features or PS_FEATURES
    work = add_lalonde_features(df)
    x = sm.add_constant(work[features], has_constant="add")
    model = sm.Logit(work["treat"], x).fit(disp=False, maxiter=200)
    work["ps"] = model.predict(x)
    work["logit_ps"] = np.log(work["ps"].clip(1e-6, 1 - 1e-6) / (1 - work["ps"].clip(1e-6, 1 - 1e-6)))
    return work, model


def restrict_common_support(df: pd.DataFrame) -> pd.DataFrame:
    treated_ps = df.loc[df["treat"] == 1, "ps"]
    lo, hi = float(treated_ps.min()), float(treated_ps.max())
    keep = (df["treat"] == 1) | ((df["ps"] >= lo) & (df["ps"] <= hi))
    return df.loc[keep].copy()


def ipw_att(
    df: pd.DataFrame,
    outcome: str = "re78",
    trim_quantile: float | None = None,
) -> dict:
    """ATT inverse-probability weights: treated weight 1, control ps/(1-ps)."""
    work = df.copy()
    ps = work["ps"].clip(1e-4, 1 - 1e-4)
    weights = np.where(work["treat"] == 1, 1.0, ps / (1.0 - ps))
    if trim_quantile is not None:
        cap = np.quantile(weights[work["treat"] == 0], trim_quantile)
        weights = np.where(work["treat"] == 0, np.minimum(weights, cap), weights)
    work["ipw"] = weights
    treated = work["treat"] == 1
    control = work["treat"] == 0
    y_t = work.loc[treated, outcome].mean()
    y_c = np.average(work.loc[control, outcome], weights=work.loc[control, "ipw"])
    w_c = work.loc[control, "ipw"].to_numpy()
    ess_c = float((w_c.sum() ** 2) / np.square(w_c).sum())
    return {
        "att": float(y_t - y_c),
        "mean_treated": float(y_t),
        "mean_control_weighted": float(y_c),
        "max_control_weight": float(w_c.max()),
        "ess_control": ess_c,
        "n_treated": int(treated.sum()),
        "n_control": int(control.sum()),
        "weights": work["ipw"],
        "frame": work,
    }


def match_att(
    df: pd.DataFrame,
    outcome: str = "re78",
    caliper_sd: float = 0.2,
    replace: bool = True,
) -> dict:
    """1:1 nearest-neighbor matching on the logit propensity score."""
    treated = df.loc[df["treat"] == 1].copy()
    control = df.loc[df["treat"] == 0].copy()
    caliper = caliper_sd * float(df["logit_ps"].std(ddof=1))
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(control[["logit_ps"]])
    dist, idx = nn.kneighbors(treated[["logit_ps"]])
    within = dist[:, 0] <= caliper
    matched_treated = treated.iloc[np.flatnonzero(within)]
    matched_control = control.iloc[idx[within, 0]]
    att = float(matched_treated[outcome].mean() - matched_control[outcome].mean())
    return {
        "att": att,
        "n_treated": int(len(treated)),
        "n_matched": int(within.sum()),
        "n_unmatched": int((~within).sum()),
        "n_unique_controls": int(pd.Index(matched_control.index).nunique()),
        "caliper": caliper,
        "replace": replace,
        "matched_treated_index": matched_treated.index,
        "matched_control_index": matched_control.index,
    }


def welch_ate(df: pd.DataFrame, outcome: str = "re78") -> dict:
    treated = df.loc[df["treat"] == 1, outcome]
    control = df.loc[df["treat"] == 0, outcome]
    diff = float(treated.mean() - control.mean())
    se = float(np.sqrt(treated.var(ddof=1) / treated.size + control.var(ddof=1) / control.size))
    t_stat, p_value = stats.ttest_ind(treated, control, equal_var=False)
    ci = (diff - 1.96 * se, diff + 1.96 * se)
    return {
        "estimate": diff,
        "se": se,
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "n_treated": int(treated.size),
        "n_control": int(control.size),
    }


def cuped_adjust(
    df: pd.DataFrame,
    outcome: str,
    covariate: str,
    treat_col: str = "treat",
) -> dict:
    """CUPED using a pre-treatment covariate. Theta is estimated on the pooled sample."""
    y = df[outcome].to_numpy(dtype=float)
    x = df[covariate].to_numpy(dtype=float)
    var_x = np.var(x, ddof=1)
    theta = 0.0 if var_x == 0 else float(np.cov(y, x, ddof=1)[0, 1] / var_x)
    y_cuped = y - theta * (x - x.mean())
    work = df.copy()
    work["y_cuped"] = y_cuped
    raw = welch_ate(work, outcome)
    adj = welch_ate(work, "y_cuped")
    corr = float(np.corrcoef(y, x)[0, 1])
    return {
        "theta": theta,
        "corr_outcome_covariate": corr,
        "raw": raw,
        "cuped": adj,
        "variance_ratio": (adj["se"] ** 2) / (raw["se"] ** 2) if raw["se"] else np.nan,
        "frame": work,
    }


def bootstrap_att(
    df: pd.DataFrame,
    estimator: str,
    n_boot: int = 300,
    seed: int = 42,
    outcome: str = "re78",
) -> dict:
    """Stratified bootstrap CI for IPW or matching ATT. Propensity is refit each draw."""
    rng = np.random.default_rng(seed)
    treated = df.loc[df["treat"] == 1]
    control = df.loc[df["treat"] == 0]
    estimates = []
    for _ in range(n_boot):
        t_idx = rng.choice(treated.index.to_numpy(), size=len(treated), replace=True)
        c_idx = rng.choice(control.index.to_numpy(), size=len(control), replace=True)
        sample = pd.concat([df.loc[t_idx], df.loc[c_idx]], ignore_index=True)
        scored, _ = estimate_propensity(sample)
        scored = restrict_common_support(scored)
        if estimator == "ipw":
            estimates.append(ipw_att(scored, outcome=outcome)["att"])
        elif estimator == "match":
            estimates.append(match_att(scored, outcome=outcome)["att"])
        else:
            raise ValueError("estimator must be 'ipw' or 'match'")
    arr = np.asarray(estimates, dtype=float)
    return {
        "estimator": estimator,
        "n_boot": n_boot,
        "mean": float(arr.mean()),
        "se": float(arr.std(ddof=1)),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
        "draws": arr,
    }
