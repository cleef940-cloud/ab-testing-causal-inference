# A/B testing and causal inference readout

Should a mobile game keep a progression gate at level 30, should an e-commerce site ship a new landing page, and can observational methods recover the earnings effect of a randomized job-training program? This repository is an experimentation-team readout in Python. It runs power and sample-ratio checks, frequentist and Bayesian A/B tests, sequential-monitoring diagnostics, covariate adjustment and CUPED, then propensity-score matching and inverse-probability weighting against a randomized benchmark.

The full analysis, with executed outputs, is in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Data

| Dataset | Role | Source |
| --- | --- | --- |
| Cookie Cats gate test, 90,189 players | Product A/B test | DataCamp / Tactile Entertainment extract. Public mirror: [cookie_cats.csv](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats). Kaggle: [mursideyarkin/mobile-games-ab-testing-cookie-cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats) |
| E-commerce landing-page test, 2–24 Jan 2017 | Marketing A/B test with timestamps and country | Udacity teaching extract. Public mirror: [ab_data.csv](https://github.com/ksatola/Analyze-A-B-Test-Results). Kaggle: [zhangluyuan/ab-testing](https://www.kaggle.com/datasets/zhangluyuan/ab-testing) and [abdelrahmanrezk7/ab-testing-e-commerce-website](https://www.kaggle.com/datasets/abdelrahmanrezk7/ab-testing-e-commerce-website) |
| Lalonde NSW, CPS, and PSID extracts | Randomized benchmark plus observational comparisons | Dehejia and Wahba reanalysis files hosted by Rajeev Dehejia: [NSW data page](https://users.nber.org/~rdehejia/nswdata.html). Original study: LaLonde, *Evaluating the Econometric Evaluations of Training Programs*, AER 1986 |

Local copies live under `data/`. The notebook also downloads from the public URLs if a file is missing. On Kaggle, attach the Cookie Cats and landing-page datasets listed above and enable internet for the Lalonde files.

## Methods

- Sample size, minimum detectable effect, and power curves for two-proportion tests
- Sample-ratio mismatch chi-square checks and data-quality exclusions
- Two-proportion z-tests with Wald confidence intervals and Cohen's h
- Beta-Binomial Bayesian readouts with 95% credible intervals and expected loss
- Daily sequential replay of the landing-page test, plus a labeled A/A simulation of peeking
- Country-adjusted logistic regression for the landing page; CUPED on NSW using pre-treatment 1975 earnings
- Logistic propensity scores, common-support restriction, ATT IPW, 1:1 nearest-neighbor matching, Love plots, and bootstrap intervals that refit the propensity model

## Key results

Numbers below are from the executed notebook.

**Cookie Cats.** After dropping one implausible 49,854-round record, day-7 retention is 19.02% at gate 30 and 18.20% at gate 40. The lift is **-0.82 percentage points** (95% CI **-1.33 to -0.31**; p = **0.0016**). The Bayesian probability that gate 40 is better is **0.08%**. Day-1 retention moves the same way (-0.59 pp) but is not significant at 5% (p = 0.074). The cleaned split is 44,699 vs 45,489; the SRM p-value is **0.0085**, a mild assignment imbalance worth an engineering check. Recommendation: keep the gate at level 30.

![Cookie Cats retention by gate](figures/cookie_cats_retention.png)

![Cookie Cats day-7 posterior lift](figures/cookie_cats_bayes_day7.png)

**Landing page.** After removing 3,893 assignment/page mismatches and one duplicate user, conversion is 12.04% on the old page and 11.88% on the new page. The lift is **-0.16 percentage points** (95% CI **-0.39 to +0.08**; p = **0.19**). SRM p = 0.95. Country adjustment leaves the treatment coefficient non-significant (p = 0.19). Replaying the test day by day never produces p < 0.05. Recommendation: do not ship the new page.

**Peeking simulation.** This block is simulated A/A data, not real users. With 2,000 null experiments and 14 daily looks, a single end-of-test analysis rejected **4.4%** of the time. Stopping at the first day with p < 0.05 rejected **22.1%** of the time.

![Simulated Type I error from daily peeking](figures/peeking_type1_simulation.png)

**NSW job training.** The experimental 1978 earnings difference is **+$1,794** (95% CI **$479 to $3,109**; p = 0.008). Naive comparisons of NSW participants with CPS and PSID men give **-$8,498** and **-$15,205**. On the CPS comparison, ATT IPW estimates **+$1,650** (bootstrap 95% CI **$218 to $2,988**) and 1:1 matching estimates **+$1,653** (bootstrap 95% CI **-$445 to $3,227**). IPW reduces the largest absolute standardized mean difference from **2.43** to **0.105**. CUPED with 1975 earnings barely changes precision (correlation with 1978 earnings = 0.08). PSID overlap is poor: after IPW the comparison effective sample size is about 17.

![NSW estimator comparison](figures/lalonde_estimator_comparison.png)

## Limitations and assumption checks

- Both product tests are analyzed as randomized. SRM is checked; Cookie Cats fails a 5% SRM screen.
- Cookie Cats has no timestamps and no pre-period metric, so peeking is shown on the landing-page test and CUPED is shown on NSW.
- Landing-page mismatches are dropped rather than modeled. The public file is a teaching extract of a real 2017 test.
- Wald intervals and Beta(1,1) posteriors are large-sample tools; they agree closely at these sample sizes.
- Matching and IPW assume unconfoundedness given observed covariates, positivity, and a usable propensity model. CPS balance after IPW is acceptable. PSID balance and effective sample size are not.
- The experiment estimates an ATE in the NSW sample. Matching and IPW target the ATT for NSW participants.
- Bootstrap intervals refit the propensity score. They do not cover unmeasured confounding.
- CUPED only helps when the pre-treatment covariate predicts the outcome. That diagnostic fails for NSW 1975 earnings.

## Reproduce

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_data.py
make notebook
```

`make notebook` executes `notebooks/analysis.ipynb` in place and refreshes `figures/`. Helper modules live in `src/`. `scripts/run_analysis.py` runs the same estimators without the narrative notebook.

Kaggle: upload `notebooks/analysis.ipynb`, set the kernel id in `kaggle/kernel-metadata.json` from `KAGGLE_USERNAME` to your username, enable internet, and optionally attach the Kaggle datasets named above.

## Skills demonstrated

- Experiment design checks: power, MDE, SRM, and data-quality exclusions
- Frequentist A/B readouts with confidence intervals and effect sizes
- Bayesian decision metrics: posterior lift, credible intervals, expected loss
- Sequential monitoring and a labeled peeking simulation
- Covariate adjustment and CUPED with a pre-treatment diagnostic
- Propensity scores, overlap, IPW, matching, balance diagnostics, and comparison to a randomized benchmark
