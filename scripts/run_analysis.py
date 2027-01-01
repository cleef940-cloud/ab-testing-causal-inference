#!/usr/bin/env python3
"""Execute the full readout and write figures plus a numeric summary."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ab import (  # noqa: E402
    bayesian_proportion_readout,
    detectable_mde,
    peeking_type1_simulation,
    power_two_proportions,
    sample_ratio_mismatch,
    sequential_proportion_path,
    two_proportion_readout,
)
from src.causal import (  # noqa: E402
    balance_table,
    bootstrap_att,
    cuped_adjust,
    estimate_propensity,
    ipw_att,
    match_att,
    restrict_common_support,
    welch_ate,
)
from src.data import (  # noqa: E402
    clean_cookie_cats,
    clean_landing_page,
    load_cookie_cats,
    load_lalonde_cps,
    load_lalonde_nsw,
    load_lalonde_psid,
    load_landing_page,
)
from src.plots import (  # noqa: E402
    plot_bayesian_lift,
    plot_estimator_comparison,
    plot_lift_forest,
    plot_love,
    plot_peeking_simulation,
    plot_power_curve,
    plot_propensity_overlap,
    plot_retention_bars,
    plot_sequential,
    set_style,
)

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def _readout_dict(r) -> dict:
    return {
        "metric": r.metric,
        "n_control": r.n_control,
        "n_treatment": r.n_treatment,
        "rate_control": r.rate_control,
        "rate_treatment": r.rate_treatment,
        "absolute_lift": r.absolute_lift,
        "relative_lift": r.relative_lift,
        "p_value": r.p_value,
        "ci_low": r.ci_low,
        "ci_high": r.ci_high,
        "cohens_h": r.cohens_h,
    }


def main() -> None:
    set_style()
    summary: dict = {}

    # ----- Cookie Cats -----
    cats_raw = load_cookie_cats()
    cats, dropped = clean_cookie_cats(cats_raw)
    n30 = int((cats.version == "gate_30").sum())
    n40 = int((cats.version == "gate_40").sum())
    srm_cats = sample_ratio_mismatch(n30, n40)
    ret1 = two_proportion_readout(
        cats.loc[cats.version == "gate_30", "retention_1"],
        cats.loc[cats.version == "gate_40", "retention_1"],
        "retention_1",
    )
    ret7 = two_proportion_readout(
        cats.loc[cats.version == "gate_30", "retention_7"],
        cats.loc[cats.version == "gate_40", "retention_7"],
        "retention_7",
    )
    bayes7 = bayesian_proportion_readout(
        cats.loc[cats.version == "gate_30", "retention_7"],
        cats.loc[cats.version == "gate_40", "retention_7"],
        "retention_7",
    )
    bayes1 = bayesian_proportion_readout(
        cats.loc[cats.version == "gate_30", "retention_1"],
        cats.loc[cats.version == "gate_40", "retention_1"],
        "retention_1",
    )
    mde7 = detectable_mde(ret7.rate_control, n_per_arm=min(n30, n40))
    power_1pp = power_two_proportions(ret7.rate_control, -0.01)
    summary["cookie_cats"] = {
        "n_raw": int(len(cats_raw)),
        "n_dropped_outlier": int(len(dropped)),
        "srm": srm_cats,
        "retention_1": _readout_dict(ret1),
        "retention_7": _readout_dict(ret7),
        "bayes_retention_1": {k: v for k, v in bayes1.items() if not isinstance(v, np.ndarray)},
        "bayes_retention_7": {k: v for k, v in bayes7.items() if not isinstance(v, np.ndarray)},
        "mde_day7": mde7,
        "n_for_1pp_day7": power_1pp,
        "rounds_median": cats.groupby("version")["sum_gamerounds"].median().to_dict(),
    }
    plot_retention_bars([ret1, ret7], FIG / "cookie_cats_retention.png")
    plot_bayesian_lift(
        bayes7,
        FIG / "cookie_cats_bayes_day7.png",
        "Cookie Cats day-7 retention: posterior of gate_40 − gate_30",
    )
    plot_power_curve(
        ret7.rate_control,
        np.arange(5000, 60001, 1000),
        [-0.005, -0.008, -0.010, -0.015],
        FIG / "cookie_cats_power.png",
        "Power for day-7 retention, baseline = gate_30 rate",
    )
    plot_lift_forest(
        [
            {
                "label": "Day-1 retention",
                "estimate": ret1.absolute_lift,
                "ci_low": ret1.ci_low,
                "ci_high": ret1.ci_high,
            },
            {
                "label": "Day-7 retention",
                "estimate": ret7.absolute_lift,
                "ci_low": ret7.ci_low,
                "ci_high": ret7.ci_high,
            },
        ],
        FIG / "cookie_cats_lift_forest.png",
        "Cookie Cats: absolute lift with 95% Wald CIs",
        "gate_40 − gate_30",
    )

    # ----- Landing page -----
    landing_raw = load_landing_page()
    landing, clean_report = clean_landing_page(landing_raw)
    n_c = int((landing.group == "control").sum())
    n_t = int((landing.group == "treatment").sum())
    srm_land = sample_ratio_mismatch(n_c, n_t)
    conv = two_proportion_readout(
        landing.loc[landing.group == "control", "converted"],
        landing.loc[landing.group == "treatment", "converted"],
        "converted",
    )
    bayes_c = bayesian_proportion_readout(
        landing.loc[landing.group == "control", "converted"],
        landing.loc[landing.group == "treatment", "converted"],
        "converted",
    )
    seq = sequential_proportion_path(
        landing, "timestamp", "group", "converted", "control", "treatment"
    )
    logit = smf.logit("converted ~ treat + C(country)", data=landing).fit(disp=False)
    country_rates = (
        landing.groupby(["country", "group"])["converted"].agg(["mean", "count"]).reset_index()
    )
    summary["landing"] = {
        "clean": clean_report,
        "srm": srm_land,
        "conversion": _readout_dict(conv),
        "bayes": {k: v for k, v in bayes_c.items() if not isinstance(v, np.ndarray)},
        "logit_treat_coef": float(logit.params["treat"]),
        "logit_treat_p": float(logit.pvalues["treat"]),
        "logit_treat_ci": [float(x) for x in logit.conf_int().loc["treat"].tolist()],
        "country_rates": country_rates.to_dict(orient="records"),
        "seq_min_p": float(seq.p_value.min()),
        "seq_any_sig": bool(seq.significant_05.any()),
        "seq_days": int(len(seq)),
    }
    plot_sequential(
        seq,
        FIG / "landing_sequential.png",
        "Landing-page test: cumulative lift and p-value by day",
    )
    plot_bayesian_lift(
        bayes_c,
        FIG / "landing_bayes.png",
        "Landing page: posterior of new-page − old-page conversion",
    )

    sim = peeking_type1_simulation()
    summary["peeking_simulation"] = {k: v for k, v in sim.items() if k != "first_hit_day"}
    plot_peeking_simulation(sim, FIG / "peeking_type1_simulation.png")

    # ----- Lalonde -----
    nsw = load_lalonde_nsw()
    cps = load_lalonde_cps()
    psid = load_lalonde_psid()
    exp = welch_ate(nsw)
    cuped = cuped_adjust(nsw, outcome="re78", covariate="re75")
    naive_cps = welch_ate(cps)
    naive_psid = welch_ate(psid)
    nsw_balance = balance_table(nsw)

    cps_scored, cps_model = estimate_propensity(cps)
    cps_cs = restrict_common_support(cps_scored)
    ipw = ipw_att(cps_cs)
    matched = match_att(cps_cs)
    bal_before = balance_table(cps_scored)
    bal_ipw = balance_table(ipw["frame"], weights=ipw["weights"])

    # matched balance
    mt = cps_cs.loc[matched["matched_treated_index"]]
    mc = cps_cs.loc[matched["matched_control_index"]].copy()
    # rebuild a matched sample with unique rows for balance: treated + matched controls with weights = match counts
    control_weights = (
        pd.Series(matched["matched_control_index"]).value_counts().rename("w")
    )
    matched_frame = pd.concat(
        [
            mt.assign(_w=1.0),
            cps_cs.loc[control_weights.index].assign(_w=control_weights.values),
        ]
    )
    # For SMD after matching, compare treated matches to control matches (with replacement already expanded)
    matched_pairs = pd.concat(
        [mt.assign(treat=1), mc.assign(treat=0)],
        ignore_index=True,
    )
    bal_match = balance_table(matched_pairs)

    print("Bootstrapping CPS IPW and matching CIs...")
    boot_ipw = bootstrap_att(cps, "ipw", n_boot=250, seed=42)
    boot_match = bootstrap_att(cps, "match", n_boot=250, seed=43)

    psid_scored, _ = estimate_propensity(psid)
    psid_cs = restrict_common_support(psid_scored)
    ipw_psid = ipw_att(psid_cs)
    match_psid = match_att(psid_cs)
    bal_psid_before = balance_table(psid_scored)
    bal_psid_ipw = balance_table(ipw_psid["frame"], weights=ipw_psid["weights"])

    summary["lalonde"] = {
        "experimental": exp,
        "cuped": {
            "theta": cuped["theta"],
            "corr": cuped["corr_outcome_covariate"],
            "raw": cuped["raw"],
            "cuped": cuped["cuped"],
            "variance_ratio": cuped["variance_ratio"],
        },
        "nsw_max_abs_smd": float(nsw_balance.smd.abs().max()),
        "naive_cps": naive_cps,
        "naive_psid": naive_psid,
        "cps_ipw": {k: v for k, v in ipw.items() if k not in {"weights", "frame"}},
        "cps_match": {k: v for k, v in matched.items() if "index" not in k},
        "cps_ipw_boot": {k: v for k, v in boot_ipw.items() if k != "draws"},
        "cps_match_boot": {k: v for k, v in boot_match.items() if k != "draws"},
        "cps_max_abs_smd_before": float(bal_before.smd.abs().max()),
        "cps_max_abs_smd_ipw": float(bal_ipw.smd.abs().max()),
        "cps_max_abs_smd_match": float(bal_match.smd.abs().max()),
        "cps_common_support_n": int(len(cps_cs)),
        "psid_ipw": {k: v for k, v in ipw_psid.items() if k not in {"weights", "frame"}},
        "psid_match": {k: v for k, v in match_psid.items() if "index" not in k},
        "psid_max_abs_smd_before": float(bal_psid_before.smd.abs().max()),
        "psid_max_abs_smd_ipw": float(bal_psid_ipw.smd.abs().max()),
        "logit_note": str(cps_model.mle_retvals),
    }

    plot_love(
        bal_before,
        bal_ipw,
        FIG / "lalonde_cps_love_ipw.png",
        "CPS comparison: covariate balance before and after IPW",
    )
    plot_propensity_overlap(
        cps_scored,
        FIG / "lalonde_cps_overlap.png",
        "Propensity overlap: NSW treated vs CPS comparison",
    )
    plot_estimator_comparison(
        [
            {
                "label": "Experimental NSW (ATE)",
                "estimate": exp["estimate"],
                "ci_low": exp["ci_low"],
                "ci_high": exp["ci_high"],
            },
            {
                "label": "NSW + CUPED (re75)",
                "estimate": cuped["cuped"]["estimate"],
                "ci_low": cuped["cuped"]["ci_low"],
                "ci_high": cuped["cuped"]["ci_high"],
            },
            {
                "label": "Naive NSW vs CPS",
                "estimate": naive_cps["estimate"],
                "ci_low": naive_cps["ci_low"],
                "ci_high": naive_cps["ci_high"],
            },
            {
                "label": "IPW ATT vs CPS",
                "estimate": ipw["att"],
                "ci_low": boot_ipw["ci_low"],
                "ci_high": boot_ipw["ci_high"],
            },
            {
                "label": "1:1 matching ATT vs CPS",
                "estimate": matched["att"],
                "ci_low": boot_match["ci_low"],
                "ci_high": boot_match["ci_high"],
            },
            {
                "label": "Naive NSW vs PSID",
                "estimate": naive_psid["estimate"],
                "ci_low": naive_psid["ci_low"],
                "ci_high": naive_psid["ci_high"],
            },
        ],
        FIG / "lalonde_estimator_comparison.png",
    )

    out = ROOT / "figures" / "summary.json"
    # numpy types
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        return o

    out.write_text(json.dumps(conv(summary), indent=2))
    print(json.dumps(conv(summary), indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
