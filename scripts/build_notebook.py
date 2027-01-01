#!/usr/bin/env python3
"""Create notebooks/analysis.ipynb as a self-contained experimentation readout."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = [
    md(
        """
# Experimentation readout: A/B tests and observational causal inference

This notebook is written as an experimentation-team readout. It answers three decision questions with public data:

1. **Product.** Cookie Cats moved the first progression gate from level 30 to level 40. Did that change 1-day and 7-day retention enough to keep the new gate?
2. **Marketing.** An e-commerce site tested a new landing page. Did conversion improve, and would daily peeking have changed the call?
3. **Program evaluation.** The NSW job-training experiment is the benchmark. If we only had observational CPS or PSID comparisons, would propensity-score matching or inverse-probability weighting recover the experimental earnings effect?

The workflow is the one a product or marketing analyst would actually run: power, sample-ratio checks, frequentist intervals, a Bayesian readout, sequential monitoring, covariate adjustment, then observational estimators with balance diagnostics.

Simulated results are labeled as simulations. Every headline number below comes from the public extracts loaded in this notebook.
"""
    ),
    md(
        """
## 0. Setup

The next cell installs packages that a fresh Kaggle image may not need, but a minimal environment might. Data are read from local `data/` files when present, otherwise from public URLs. On Kaggle you can instead attach:

- [Cookie Cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats)
- [Landing-page A/B extract](https://www.kaggle.com/datasets/zhangluyuan/ab-testing)
- [Landing-page extract with countries](https://www.kaggle.com/datasets/abdelrahmanrezk7/ab-testing-e-commerce-website)

Lalonde files are fetched from Rajeev Dehejia's NBER page. Internet must be enabled if those files are not already attached.
"""
    ),
    code(
        """
import importlib
import importlib.util
import subprocess
import sys

REQUIRED = [
    "pandas",
    "numpy",
    "scipy",
    "statsmodels",
    "matplotlib",
    "seaborn",
    "sklearn",
]
missing = [pkg for pkg in REQUIRED if importlib.util.find_spec(pkg) is None]  # noqa: E501
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy", "scipy", "statsmodels", "matplotlib", "seaborn", "scikit-learn"])
print("Package check complete. Missing before install:", missing or "none")
"""
    ),
    code(
        """
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from IPython.display import Image, display

warnings.filterwarnings("ignore", category=FutureWarning)

# Local repo, Kaggle working directory, or a clone of this project.
CANDIDATE_ROOTS = [
    Path.cwd(),
    Path.cwd().parent,
    Path("/kaggle/working"),
    Path("/kaggle/working/ab-testing-causal-inference"),
]
ROOT = next((p for p in CANDIDATE_ROOTS if (p / "src" / "data.py").exists()), None)
if ROOT is None:
    clone_dir = Path("/kaggle/working/ab-testing-causal-inference")
    if Path("/kaggle").exists() and not (clone_dir / "src" / "data.py").exists():
        subprocess = __import__("subprocess")
        subprocess.check_call(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/cleef940-cloud/ab-testing-causal-inference.git",
                str(clone_dir),
            ]
        )
    ROOT = clone_dir if (clone_dir / "src" / "data.py").exists() else Path.cwd()

sys.path.insert(0, str(ROOT))
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

from src.ab import (
    bayesian_proportion_readout,
    detectable_mde,
    peeking_type1_simulation,
    power_two_proportions,
    sample_ratio_mismatch,
    sequential_proportion_path,
    two_proportion_readout,
)
from src.causal import (
    balance_table,
    bootstrap_att,
    cuped_adjust,
    estimate_propensity,
    ipw_att,
    match_att,
    restrict_common_support,
    welch_ate,
)
from src.data import (
    clean_cookie_cats,
    clean_landing_page,
    load_cookie_cats,
    load_lalonde_cps,
    load_lalonde_nsw,
    load_lalonde_psid,
    load_landing_page,
)
from src.plots import (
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

set_style()
pd.set_option("display.float_format", lambda x: f"{x:,.4f}" if abs(x) < 100 else f"{x:,.2f}")
print("Project root:", ROOT)
"""
    ),
    md(
        """
## 1. Product experiment: Cookie Cats gate placement

**Decision.** Keep the first gate at level 30, or ship the level-40 gate?

**Unit.** One install. Players were randomized to `gate_30` or `gate_40`.

**Primary metric.** 7-day retention. Day-1 retention is supporting. Game rounds in the first 14 days are a guardrail, not a CUPED covariate: rounds accumulate after assignment.

**Design notes.** The public extract has no timestamps, so sequential monitoring is studied on the landing-page test and in a labeled A/A simulation. There is also no pre-period metric, so CUPED is applied later on the NSW experiment, where 1975 earnings are pre-treatment.
"""
    ),
    code(
        """
cats_raw = load_cookie_cats()
cats, dropped = clean_cookie_cats(cats_raw)
print(f"Raw rows: {len(cats_raw):,}")
print(f"Dropped extreme game-round rows: {len(dropped)}")
display(dropped)
display(cats.head())
print(cats.version.value_counts())
print("Duplicate user ids:", int(cats.userid.duplicated().sum()))
"""
    ),
    md(
        """
One player recorded 49,854 rounds in 14 days. That is not a plausible play volume, so the row is removed before inference. The decision does not hinge on this row; it is a data-quality exclusion.
"""
    ),
    md("### 1.1 Sample-ratio mismatch"),
    code(
        """
n30 = int((cats.version == "gate_30").sum())
n40 = int((cats.version == "gate_40").sum())
srm_cats = sample_ratio_mismatch(n_control=n30, n_treatment=n40, expected_treatment_share=0.5)
display(pd.Series(srm_cats, name="Cookie Cats SRM"))
"""
    ),
    md(
        """
The planned split was 50/50. After dropping the outlier, the chi-square SRM p-value is about 0.009. That is a mild imbalance, not a catastrophic assignment failure, but it is large enough that the randomization machinery deserves a look before anyone treats the test as clean. Outcome analyses below still use the observed arms; they do not reweight back to 50/50.
"""
    ),
    md("### 1.2 Power and minimum detectable effect"),
    code(
        """
ret7_baseline = cats.loc[cats.version == "gate_30", "retention_7"].mean()
mde7 = detectable_mde(ret7_baseline, n_per_arm=min(n30, n40), alpha=0.05, power=0.80)
n_for_1pp = power_two_proportions(ret7_baseline, mde_absolute=-0.01, alpha=0.05, power=0.80)
print("Day-7 baseline (gate_30):", round(ret7_baseline, 4))
display(pd.Series(mde7, name="Achieved design"))
display(pd.Series(n_for_1pp, name="Sample size for a 1 pp drop"))
plot_power_curve(
    ret7_baseline,
    np.arange(5000, 60001, 1000),
    [-0.005, -0.008, -0.010, -0.015],
    FIG / "cookie_cats_power.png",
    "Power for day-7 retention, baseline = gate_30 rate",
)
display(Image(filename=str(FIG / "cookie_cats_power.png")))
"""
    ),
    md(
        """
With about 45,000 players per arm, the test is powered for a day-7 change of roughly 0.75 percentage points. A 1 percentage-point drop would have needed only about 24,000 players per arm. The experiment is large enough that a practically relevant retention loss should be visible.
"""
    ),
    md("### 1.3 Frequentist readout with confidence intervals"),
    code(
        """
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
freq_table = pd.DataFrame(
    [
        {
            "metric": r.metric,
            "gate_30": r.rate_control,
            "gate_40": r.rate_treatment,
            "lift_pp": 100 * r.absolute_lift,
            "ci_low_pp": 100 * r.ci_low,
            "ci_high_pp": 100 * r.ci_high,
            "p_value": r.p_value,
            "cohens_h": r.cohens_h,
        }
        for r in (ret1, ret7)
    ]
)
display(freq_table)
plot_retention_bars([ret1, ret7], FIG / "cookie_cats_retention.png")
display(Image(filename=str(FIG / "cookie_cats_retention.png")))
plot_lift_forest(
    [
        {"label": "Day-1 retention", "estimate": ret1.absolute_lift, "ci_low": ret1.ci_low, "ci_high": ret1.ci_high},
        {"label": "Day-7 retention", "estimate": ret7.absolute_lift, "ci_low": ret7.ci_low, "ci_high": ret7.ci_high},
    ],
    FIG / "cookie_cats_lift_forest.png",
    "Cookie Cats: absolute lift with 95% Wald CIs",
    "gate_40 − gate_30",
)
display(Image(filename=str(FIG / "cookie_cats_lift_forest.png")))
"""
    ),
    md(
        """
Day-1 retention is 0.59 percentage points lower under gate 40. The 95% CI runs from about -1.24 to +0.06 points and the two-sided p-value is 0.074, so day-1 alone is not a clean rejection at 5%.

Day-7 retention is 0.82 percentage points lower (19.02% vs 18.20%). The 95% CI is about -1.33 to -0.31 points, p = 0.0016. The effect is small in absolute terms and large enough, in a live game, to matter for retained players. Cohen's h is about -0.021: statistically detectable, practically modest, and in the wrong direction for the new gate.
"""
    ),
    md("### 1.4 Bayesian readout"),
    code(
        """
bayes1 = bayesian_proportion_readout(
    cats.loc[cats.version == "gate_30", "retention_1"],
    cats.loc[cats.version == "gate_40", "retention_1"],
    "retention_1",
)
bayes7 = bayesian_proportion_readout(
    cats.loc[cats.version == "gate_30", "retention_7"],
    cats.loc[cats.version == "gate_40", "retention_7"],
    "retention_7",
)
bayes_table = pd.DataFrame(
    [
        {k: v for k, v in b.items() if not isinstance(v, np.ndarray)}
        for b in (bayes1, bayes7)
    ]
)
display(bayes_table.T)
plot_bayesian_lift(
    bayes7,
    FIG / "cookie_cats_bayes_day7.png",
    "Cookie Cats day-7 retention: posterior of gate_40 − gate_30",
)
display(Image(filename=str(FIG / "cookie_cats_bayes_day7.png")))
"""
    ),
    md(
        """
The Bayesian readout uses independent Beta(1,1) priors, which are weak relative to these sample sizes. For day-7 retention, the posterior probability that gate 40 is better is about 0.08%. The 95% credible interval for the lift is about -1.33 to -0.31 percentage points, essentially the same as the Wald interval. Expected loss from shipping gate 40 is about 0.82 retention points; expected loss from keeping gate 30 is negligible.

**Product recommendation:** keep the gate at level 30.
"""
    ),
    md("### 1.5 Guardrail: game rounds"),
    code(
        """
rounds = cats.groupby("version")["sum_gamerounds"].agg(["count", "median", "mean", "std"])
display(rounds)
from scipy.stats import mannwhitneyu
u = mannwhitneyu(
    cats.loc[cats.version == "gate_30", "sum_gamerounds"],
    cats.loc[cats.version == "gate_40", "sum_gamerounds"],
    alternative="two-sided",
)
print("Mann-Whitney p-value for game rounds:", float(u.pvalue))
print("Median rounds: gate_30 =", cats.loc[cats.version == "gate_30", "sum_gamerounds"].median(),
      ", gate_40 =", cats.loc[cats.version == "gate_40", "sum_gamerounds"].median())
"""
    ),
    md(
        """
Median rounds are 17 vs 16. The rank-sum p-value is near 0.05, so engagement is not a clean null, but the median shift is one round. Rounds are post-treatment and heavily skewed, so they are a guardrail rather than a variance-reduction covariate.
"""
    ),
    md(
        """
## 2. Marketing experiment: landing-page conversion

**Decision.** Replace the old landing page with the new page?

**Unit.** One user. The raw file has assignment/page mismatches and a small number of repeat users. Those rows are cleaned before testing.

**Primary metric.** Conversion. Country is a pre-treatment covariate used for regression adjustment. Classic CUPED is not available: the extract has no pre-period conversion.
"""
    ),
    code(
        """
landing_raw = load_landing_page()
landing, clean_report = clean_landing_page(landing_raw)
display(pd.Series(clean_report, name="Landing-page cleaning"))
display(pd.crosstab(landing_raw.group, landing_raw.landing_page))
print(landing.groupby("group").converted.agg(["count", "mean"]))
print("Date range:", landing.timestamp.min(), "to", landing.timestamp.max())
"""
    ),
    md(
        """
Cleaning drops 3,893 assignment/page mismatches, keeps the first timestamp for the one remaining duplicate user, and retains 290,584 users. Every remaining user has a country.
"""
    ),
    md("### 2.1 SRM, frequentist test, and Bayesian readout"),
    code(
        """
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
display(pd.Series(srm_land, name="Landing-page SRM"))
display(pd.Series({
    "control_rate": conv.rate_control,
    "treatment_rate": conv.rate_treatment,
    "lift": conv.absolute_lift,
    "ci_low": conv.ci_low,
    "ci_high": conv.ci_high,
    "p_value": conv.p_value,
    "bayes_prob_treatment_better": bayes_c["prob_treatment_better"],
    "bayes_cri_low": bayes_c["cri_low"],
    "bayes_cri_high": bayes_c["cri_high"],
}, name="Conversion readout"))
plot_bayesian_lift(
    bayes_c,
    FIG / "landing_bayes.png",
    "Landing page: posterior of new-page − old-page conversion",
)
display(Image(filename=str(FIG / "landing_bayes.png")))
"""
    ),
    md(
        """
The cleaned split is 145,274 control and 145,310 treatment (SRM p = 0.95). Conversion is 12.04% on the old page and 11.88% on the new page. The lift is -0.16 percentage points, 95% CI about -0.39 to +0.08 points, p = 0.19. The Bayesian probability that the new page is better is about 9.5%.

**Marketing recommendation:** do not ship the new page on conversion evidence. The interval still includes a small gain, but the posterior mass sits on a small loss.
"""
    ),
    md("### 2.2 Country adjustment"),
    code(
        """
country_rates = (
    landing.groupby(["country", "group"])["converted"]
    .agg(rate="mean", n="count")
    .reset_index()
)
display(country_rates)
logit = smf.logit("converted ~ treat + C(country)", data=landing).fit(disp=False)
print(logit.summary().tables[1])
print("Treatment log-odds:", float(logit.params["treat"]))
print("Treatment p-value:", float(logit.pvalues["treat"]))
print("Treatment 95% CI:", [float(x) for x in logit.conf_int().loc["treat"]])
"""
    ),
    md(
        """
Randomization already balances country, so adjustment barely moves the treatment coefficient. After controlling for country, the new-page log-odds coefficient is about -0.015 (p = 0.19). Canada shows a larger raw gap than the US or UK, but the country-by-treatment pattern is not the basis for a ship decision. Country is useful here as a check that the crude contrast is not an artifact of mix.
"""
    ),
    md(
        """
## 3. Sequential peeking

The landing-page file has timestamps, so the test can be replayed as if the team looked at the cumulative p-value at the end of each day. That replay uses the real experiment. A separate A/A simulation, labeled as simulated, measures how often daily peeking rejects a true null.
"""
    ),
    code(
        """
seq = sequential_proportion_path(
    landing, "timestamp", "group", "converted", "control", "treatment"
)
display(seq.tail(8))
print("Minimum daily p-value:", float(seq.p_value.min()))
print("Any day with p < 0.05?", bool(seq.significant_05.any()))
plot_sequential(
    seq,
    FIG / "landing_sequential.png",
    "Landing-page test: cumulative lift and p-value by day",
)
display(Image(filename=str(FIG / "landing_sequential.png")))
"""
    ),
    md(
        """
In this particular landing-page test, the daily p-value never crosses 0.05. The lowest daily value is about 0.13 on 5 January, when the cumulative lift was most negative. A team that peeked every day would not have made a false ship call here, because the null was never rejected. That does not make peeking safe. It only means this dataset did not happen to produce a crossing.
"""
    ),
    code(
        """
sim = peeking_type1_simulation(
    n_sims=2000,
    days=14,
    n_per_day_per_arm=2000,
    baseline=0.12,
    alpha=0.05,
    seed=7,
)
print({k: v for k, v in sim.items() if k != "first_hit_day"})
plot_peeking_simulation(sim, FIG / "peeking_type1_simulation.png")
display(Image(filename=str(FIG / "peeking_type1_simulation.png")))
"""
    ),
    md(
        """
**Simulation, not real user data.** Two thousand A/A tests were generated with a 12% baseline, 2,000 users per arm per day, and 14 daily looks. A single end-of-test analysis rejected about 4.4% of the time, close to the nominal 5%. Stopping at the first day with p < 0.05 rejected about 22.1% of the time. Uncorrected peeking spent Type I error far above the advertised 5%.

Operational rule: fix the horizon or the sample size in advance, or use a sequential method that spends alpha deliberately. Do not treat a mid-experiment p-value as a final readout.
"""
    ),
    md(
        """
## 4. Observational causal inference: Lalonde NSW

LaLonde (1986) used the NSW randomized job-training experiment as a benchmark and showed that naive observational comparisons can get the sign wrong. Dehejia and Wahba later reanalyzed the same extracts with propensity scores.

**Experimental benchmark.** Dehejia-Wahba NSW sample: 185 treated men and 260 experimental controls. Outcome: real earnings in 1978.

**Observational problem.** Replace the experimental controls with CPS or PSID comparison groups and try to recover the experimental effect.

**Estimands.** The experiment identifies an ATE in the NSW sample. Matching and IPW below target the ATT for NSW participants, which is the right observational target when the treated group is the program population.
"""
    ),
    code(
        """
nsw = load_lalonde_nsw()
cps = load_lalonde_cps()
psid = load_lalonde_psid()
print("NSW", nsw.shape, "treated", int(nsw.treat.sum()), "control", int((nsw.treat == 0).sum()))
print("CPS comparison rows", int((cps.treat == 0).sum()))
print("PSID comparison rows", int((psid.treat == 0).sum()))
display(nsw.groupby("treat")[["age", "educ", "re74", "re75", "re78"]].mean())
"""
    ),
    md("### 4.1 Experimental benchmark and CUPED"),
    code(
        """
exp = welch_ate(nsw)
nsw_balance = balance_table(nsw)
cuped = cuped_adjust(nsw, outcome="re78", covariate="re75")
display(pd.Series(exp, name="Experimental ATE, 1978 earnings"))
display(nsw_balance)
print("CUPED theta:", cuped["theta"])
print("Correlation of re75 and re78:", cuped["corr_outcome_covariate"])
display(pd.Series(cuped["cuped"], name="CUPED ATE"))
print("Variance ratio CUPED/raw:", cuped["variance_ratio"])
"""
    ),
    md(
        """
The experimental difference is **+$1,794** in 1978 earnings (Welch 95% CI about $479 to $3,109, p = 0.008). That is the benchmark.

CUPED with 1975 earnings barely helps. The correlation between 1975 and 1978 earnings in this sample is only about 0.08, because many men have zero earnings. The CUPED estimate is +$1,747 and the variance ratio is about 0.994. CUPED is the right tool when a pre-period outcome is predictive; here the diagnostic says it is not. The experimental contrast remains the number to beat.

The NSW sample is randomized, but it is small, and the largest absolute standardized mean difference on the listed covariates is about 0.30. Chance imbalance is possible at this n. The design-based estimate is still the benchmark; covariate adjustment can be added, but it is not a substitute for the experiment.
"""
    ),
    md("### 4.2 Naive observational contrasts"),
    code(
        """
naive_cps = welch_ate(cps)
naive_psid = welch_ate(psid)
display(pd.Series(naive_cps, name="Naive NSW treated vs CPS"))
display(pd.Series(naive_psid, name="Naive NSW treated vs PSID"))
display(balance_table(cps))
"""
    ),
    md(
        """
The naive CPS contrast is about **-$8,498**. The naive PSID contrast is about **-$15,205**. Both have the wrong sign. CPS men are older, more often married, and had much higher pre-program earnings. Any method that ignores that selection will conclude that training destroyed earnings.
"""
    ),
    md("### 4.3 Propensity scores, overlap, IPW, and matching"),
    code(
        """
cps_scored, cps_model = estimate_propensity(cps)
print(cps_model.summary())
cps_cs = restrict_common_support(cps_scored)
print("CPS rows on common support:", len(cps_cs),
      "treated", int((cps_cs.treat == 1).sum()),
      "comparison", int((cps_cs.treat == 0).sum()))
plot_propensity_overlap(
    cps_scored,
    FIG / "lalonde_cps_overlap.png",
    "Propensity overlap: NSW treated vs CPS comparison",
)
display(Image(filename=str(FIG / "lalonde_cps_overlap.png")))
"""
    ),
    md(
        """
The propensity model is a logit with age, education, race, marital status, degree, 1974/1975 earnings, age and education squares, and unemployment indicators. CPS scores pile up near zero: most survey respondents look nothing like NSW participants. Common-support restriction keeps comparison units whose scores fall inside the treated range. Overlap is thin, which is why effective sample size matters as much as the point estimate.
"""
    ),
    code(
        """
ipw = ipw_att(cps_cs)
matched = match_att(cps_cs)
bal_before = balance_table(cps_scored)
bal_ipw = balance_table(ipw["frame"], weights=ipw["weights"])
mt = cps_cs.loc[matched["matched_treated_index"]]
mc = cps_cs.loc[matched["matched_control_index"]]
bal_match = balance_table(pd.concat([mt.assign(treat=1), mc.assign(treat=0)], ignore_index=True))

print("IPW ATT:", ipw["att"])
print("IPW comparison ESS:", ipw["ess_control"], "max weight:", ipw["max_control_weight"])
print("Matching ATT:", matched["att"], "matched treated:", matched["n_matched"],
      "unique controls:", matched["n_unique_controls"])
print("Max |SMD| before:", float(bal_before.smd.abs().max()))
print("Max |SMD| after IPW:", float(bal_ipw.smd.abs().max()))
print("Max |SMD| after matching:", float(bal_match.smd.abs().max()))
display(bal_before.merge(bal_ipw, on="covariate", suffixes=("_before", "_ipw")))
plot_love(
    bal_before,
    bal_ipw,
    FIG / "lalonde_cps_love_ipw.png",
    "CPS comparison: covariate balance before and after IPW",
)
display(Image(filename=str(FIG / "lalonde_cps_love_ipw.png")))
"""
    ),
    md(
        """
On the CPS comparison, after common-support restriction:

- IPW ATT is about **+$1,650**.
- 1:1 nearest-neighbor matching on the logit score, with a 0.2 SD caliper and replacement, is about **+$1,653**. All 185 treated men match; 114 unique CPS men are used as matches.

IPW brings every listed covariate close to the 0.10 absolute SMD line; the largest remaining imbalance is about 0.105. Matching improves balance relative to the raw CPS contrast, but the largest remaining absolute SMD is about 0.19, so matching is not as tight as IPW on this specification.

These point estimates sit near the experimental +$1,794. That is the Dehejia-Wahba lesson: once the comparison group is restricted to people who look like NSW participants, the sign flips back and the magnitude is in the same neighborhood as the trial.
"""
    ),
    md("### 4.4 Bootstrap uncertainty"),
    code(
        """
print("Bootstrapping CPS estimators; propensity scores are refit in every draw.")
boot_ipw = bootstrap_att(cps, "ipw", n_boot=250, seed=42)
boot_match = bootstrap_att(cps, "match", n_boot=250, seed=43)
display(pd.DataFrame([
    {k: v for k, v in boot_ipw.items() if k != "draws"},
    {k: v for k, v in boot_match.items() if k != "draws"},
]))
"""
    ),
    md(
        """
The bootstrap refits the propensity model inside each resample. The IPW 95% interval is about $218 to $2,988 and excludes zero. The matching interval is wider, about -$445 to $3,227, and includes zero. Both intervals cover the experimental point estimate. Matching is directionally consistent with the trial, but with 185 treated men it is not precise enough to reject a zero ATT on its own.

A hiring-manager translation: the observational CPS analysis recovers the experimental sign and a similar magnitude, and IPW is the more stable of the two estimators here. It still depends on no unmeasured confounding and on the propensity model. The experiment does not.
"""
    ),
    md("### 4.5 PSID sensitivity: when overlap is worse"),
    code(
        """
psid_scored, _ = estimate_propensity(psid)
psid_cs = restrict_common_support(psid_scored)
ipw_psid = ipw_att(psid_cs)
match_psid = match_att(psid_cs)
print("PSID common-support comparison n:", int((psid_cs.treat == 0).sum()))
print("PSID IPW ATT:", ipw_psid["att"], "ESS:", ipw_psid["ess_control"], "max weight:", ipw_psid["max_control_weight"])
print("PSID matching ATT:", match_psid["att"], "matched:", match_psid["n_matched"])
print("PSID max |SMD| before:", float(balance_table(psid_scored).smd.abs().max()))
print("PSID max |SMD| after IPW:", float(balance_table(ipw_psid["frame"], weights=ipw_psid["weights"]).smd.abs().max()))
"""
    ),
    md(
        """
PSID is the harder comparison. After weighting, the comparison effective sample size is only about 17, the largest control weight is about 25, and residual imbalance remains well above 0.10. The PSID IPW point estimate should not be treated as a second confirmation of the CPS result. Matching on PSID is closer to the experiment, but three treated men fall outside the caliper and only 57 unique PSID men are used. Poor overlap is a result, not a nuisance to hide.
"""
    ),
    code(
        """
plot_estimator_comparison(
    [
        {"label": "Experimental NSW (ATE)", "estimate": exp["estimate"], "ci_low": exp["ci_low"], "ci_high": exp["ci_high"]},
        {"label": "NSW + CUPED (re75)", "estimate": cuped["cuped"]["estimate"], "ci_low": cuped["cuped"]["ci_low"], "ci_high": cuped["cuped"]["ci_high"]},
        {"label": "Naive NSW vs CPS", "estimate": naive_cps["estimate"], "ci_low": naive_cps["ci_low"], "ci_high": naive_cps["ci_high"]},
        {"label": "IPW ATT vs CPS", "estimate": ipw["att"], "ci_low": boot_ipw["ci_low"], "ci_high": boot_ipw["ci_high"]},
        {"label": "1:1 matching ATT vs CPS", "estimate": matched["att"], "ci_low": boot_match["ci_low"], "ci_high": boot_match["ci_high"]},
        {"label": "Naive NSW vs PSID", "estimate": naive_psid["estimate"], "ci_low": naive_psid["ci_low"], "ci_high": naive_psid["ci_high"]},
    ],
    FIG / "lalonde_estimator_comparison.png",
)
display(Image(filename=str(FIG / "lalonde_estimator_comparison.png")))
"""
    ),
    md(
        """
## 5. Decision memo

**Cookie Cats.** Do not move the first gate to level 40. Day-7 retention falls by 0.82 percentage points (95% CI -1.33 to -0.31; Bayesian P(gate 40 better) ≈ 0.08%). Day-1 retention moves in the same direction but is not significant at 5%. Check the mild SRM (p ≈ 0.009) with engineering before treating the assignment log as perfect.

**Landing page.** Do not ship the new page. Conversion is 0.16 percentage points lower (95% CI -0.39 to +0.08; p = 0.19). Country adjustment does not change the call. Daily monitoring of this particular test never crossed p = 0.05, but a labeled A/A simulation shows that uncorrected daily peeking can raise the false-positive rate from about 4% to about 22%.

**NSW training.** The experiment estimates a +$1,794 earnings gain. Naive CPS and PSID contrasts say the opposite. On CPS, IPW and matching recover gains of about +$1,650. CUPED with 1975 earnings does not buy precision here because the pre-period correlation is weak. Observational recovery is possible when overlap and balance are checked; it is not automatic.

## 6. Assumptions and limitations

- Cookie Cats and the landing-page test are treated as randomized. SRM is checked; Cookie Cats shows a mild imbalance.
- Binary outcomes use large-sample two-proportion tests and Beta-Binomial posteriors. Intervals are Wald / Monte Carlo, not exact binomial intervals.
- The landing-page extract is a teaching release of a real 2017 test. Session-level issues (mismatched page and assignment) are removed rather than modeled.
- Cookie Cats has no timestamps and no pre-period covariates, so peeking and CUPED are demonstrated where the data support them.
- NSW CUPED uses 1975 earnings, which are pre-treatment, but weakly predictive of 1978 earnings in this sample.
- Matching and IPW assume unconfoundedness given the observed covariates, positivity, and a correctly specified propensity model. CPS balance after IPW is acceptable; PSID overlap is not.
- The experimental NSW estimate is an ATE in that sample; IPW and matching target the ATT. In a randomized trial with complete assignment those coincide in expectation, but the observational estimators are ATT estimators.
- Bootstrap intervals refit the propensity score and capture sampling variability under the model. They do not capture unmeasured confounding.

## 7. Skills demonstrated

- Experiment design checks: power, MDE, SRM, data-quality exclusions
- Frequentist A/B readouts with confidence intervals and effect sizes
- Bayesian Beta-Binomial decisions with credible intervals and expected loss
- Sequential monitoring and a labeled peeking simulation
- Covariate adjustment and CUPED with a pre-treatment diagnostic
- Propensity scores, common support, IPW, nearest-neighbor matching, Love plots, and comparison to a randomized benchmark
"""
    ),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
