"""
chamberlain_fairness.py
=======================

Simulation study for the expected-outcome baseline framework.

This is a thin driver. Every estimator lives in `chamberlain_core`, which the
two empirical scripts import as well, so a formula is defined exactly once.
(The previous version duplicated ~70% of the metric code across the three
scripts, which is how the definitions drifted apart in the first place.)

Five bias scenarios are simulated at n = 3,000 with a fixed seed. The primary
scenario is 3 (intersectional bias). For each we compute:

  * the legitimate-predictor baseline and the resulting expected
    counts, gaps and standardised gaps, with FDR-adjusted p-values and a
    bootstrap standard error;
  * the frequentist structural model;
  * the Bayesian structural model (NUTS), summarised at 95%;
  * exact inclusion-exclusion union metrics;
  * the Inequality Attribution Score, with its covariance term reported.

Single-realisation results are illustrative only. `chamberlain_replication.py`
runs 1,000 replications per scenario and is the basis for every claim about
bias, coverage, size and power.

Outputs -> tables/*.csv, results_macros.tex
Figures are built separately by `make_wires_figures.py` from these CSVs.

Runtime: roughly 10-20 minutes (6 NUTS fits).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from sklearn.metrics import roc_auc_score

import chamberlain_core as core

SEED = 42
N_OBS = 3000
N_BOOT = 500                 # bootstrap resamples for the baseline-aware SE
# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(_HERE, "tables")
os.makedirs(TABLES, exist_ok=True)

#: Prior scales for the Bayesian structural model. Stated as standard
#: deviations, which is how PyMC's `sigma` argument and Gelman et al. (2008)
#: both parameterise the Normal. The manuscript quotes the same numbers.
PRIOR_SD = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0, "delta": 0.5}


# ---------------------------------------------------------------------------
def fit_bayesian_model(df: pd.DataFrame, n_draws: int = 2000, n_tune: int = 2000,
                       seed: int = SEED, target_accept: float = 0.90):
    """Bayesian structural logistic regression via NUTS.

    Priors are weakly informative Normals on the log-odds scale following
    Gelman et al. (2008); see :data:`PRIOR_SD`.
    """
    df2 = df.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]

    X_data = df2[["X1", "X2", "X3", "X4"]].values.astype(float)
    S_data = df2[["S1", "S2", "S3"]].values.astype(float)
    I_data = df2[["S1S2", "S1S3", "S2S3"]].values.astype(float)
    Z_data = df2["Z"].values.astype(int)

    with pm.Model():
        alpha = pm.Normal("alpha", mu=0, sigma=PRIOR_SD["alpha"])
        beta = pm.Normal("beta", mu=0, sigma=PRIOR_SD["beta"], shape=4)
        gamma = pm.Normal("gamma", mu=0, sigma=PRIOR_SD["gamma"], shape=3)
        delta = pm.Normal("delta", mu=0, sigma=PRIOR_SD["delta"], shape=3)

        eta = (alpha + pt.dot(X_data, beta)
               + pt.dot(S_data, gamma) + pt.dot(I_data, delta))
        pm.Bernoulli("Z_obs", logit_p=eta, observed=Z_data)

        idata = pm.sample(draws=n_draws, tune=n_tune, chains=4,
                          random_seed=seed, target_accept=target_accept,
                          progressbar=False)
    return idata


def posterior_arrays(idata) -> dict:
    """Flatten posterior draws into the shape `core.compute_ias` expects."""
    post = idata.posterior
    return {
        "alpha": post["alpha"].values.reshape(-1),
        "beta": post["beta"].values.reshape(-1, 4),
        "gamma": post["gamma"].values.reshape(-1, 3),
        "delta": post["delta"].values.reshape(-1, 3),
    }


def summarise_frequentist(result) -> pd.DataFrame:
    params, conf, pvals = result.params, result.conf_int(), result.pvalues
    rows = []
    for i, name in enumerate(core.STRUCTURAL_NAMES):
        rows.append({
            "Parameter": name,
            "Estimate": round(params[i], 3),
            "SE": round(result.bse[i], 4),
            "OR": round(np.exp(params[i]), 2),
            "CI_lo": round(np.exp(conf[i, 0]), 2),
            "CI_hi": round(np.exp(conf[i, 1]), 2),
            "p_value": round(pvals[i], 4),
        })
    out = pd.DataFrame(rows)
    # FDR across the six protected terms only; the legitimate predictors are
    # not part of the fairness hypothesis family.
    prot = out["Parameter"].isin(core.STRUCTURAL_NAMES[5:])
    out.loc[prot, "p_fdr"] = np.round(core.fdr_bh(out.loc[prot, "p_value"].values), 4)
    return out


# ---------------------------------------------------------------------------
CACHE = os.path.join(TABLES, "_cache")


def step_frequentist() -> None:
    """Baseline, subgroup metrics (with bootstrap) and structural model."""
    os.makedirs(CACHE, exist_ok=True)
    df = core.simulate_data(n=N_OBS, scenario=3, seed=SEED)
    _, pi0 = core.fit_baseline(df)
    print(f"  Z rate = {df['Z'].mean():.3f}, "
          f"baseline AUC = {roc_auc_score(df['Z'], pi0):.3f}")
    gm = core.group_metrics(df, pi0, n_boot=N_BOOT, seed=SEED)
    fit, _ = core.fit_structural(df)
    gm.to_csv(f"{TABLES}/table2_obs_exp.csv", index=False)
    summarise_frequentist(fit).to_csv(f"{TABLES}/table3_frequentist.csv", index=False)
    core.union_metrics_ie(df, pi0).to_csv(f"{TABLES}/table6_union.csv", index=False)
    df[["X1", "X2", "X3", "X4", "S1", "S2", "S3", "Z"]].describe().T \
        .to_csv(f"{TABLES}/table1_summary.csv")
    print("  wrote tables 1, 2, 3, 6")


def step_nuts_main() -> None:
    """Posterior summary for the primary scenario."""
    os.makedirs(CACHE, exist_ok=True)
    df = core.simulate_data(n=N_OBS, scenario=3, seed=SEED)
    idata = fit_bayesian_model(df, seed=SEED)
    bayes = core.posterior_summary(idata, ci_prob=core.CI_PROB)
    bayes.to_csv(f"{TABLES}/table4_bayesian.csv")
    print(f"  max R-hat = {pd.to_numeric(bayes['r_hat'], errors='coerce').max():.4f}")


def step_ias(scenario: int) -> None:
    """IAS for one scenario, cached so the study can run in chunks."""
    os.makedirs(CACHE, exist_ok=True)
    df_sc = core.simulate_data(n=N_OBS, scenario=scenario, seed=SEED)
    fit_sc, df_sc2 = core.fit_structural(df_sc)
    idata_sc = fit_bayesian_model(df_sc, n_draws=1000, n_tune=1000, seed=SEED)
    res = core.compute_ias(df_sc2, params=np.asarray(fit_sc.params),
                           posterior=posterior_arrays(idata_sc))
    lo, hi = core.equal_tailed_interval(res["ias_post"], core.CI_PROB)
    pd.DataFrame([{
        "Scenario": scenario,
        "Label": core.SCENARIO_LABELS[scenario],
        "IAS_freq": round(res["ias_freq"], 3),
        "IAS_post_mean": round(float(np.mean(res["ias_post"])), 3),
        "IAS_post_eti_lo": round(lo, 3),
        "IAS_post_eti_hi": round(hi, 3),
        "var_M": round(res["freq_var_M"], 4),
        "var_I": round(res["freq_var_I"], 4),
        "cov_term": round(res["freq_cov_term"], 4),
        "var_total": round(res["freq_var_total"], 4),
        "IAS_on_var_total": round(res["freq_ias_on_total"], 4),
        "cov_share_of_var_total": round(res["freq_cov_share_of_total"], 4),
    }]).to_csv(f"{CACHE}/ias_s{scenario}.csv", index=False)
    print(f"  scenario {scenario}: IAS = {res['ias_freq']:.3f}, "
          f"cov share = {res['freq_cov_share_of_total']*100:+.1f}%")


def assemble() -> None:
    """Combine cached pieces into the final tables and macro file."""
    macros: dict[str, object] = {}
    df = core.simulate_data(n=N_OBS, scenario=3, seed=SEED)
    macros["simZRate"] = f"{df['Z'].mean():.3f}"
    macros["ciPct"] = f"{int(core.CI_PROB * 100)}"

    gm = pd.read_csv(f"{TABLES}/table2_obs_exp.csv")
    fm = gm.set_index("Subgroup").loc["Female ∩ Minority"]
    macros["simFMGap"] = f"{fm['G_U']:.1f}"
    macros["simFMGstar"] = f"{fm['G_star']:.2f}"
    macros["simFMGstarBoot"] = f"{fm['G_star_boot']:.2f}"
    macros["simFMObs"] = f"{int(fm['O_U'])}"
    macros["simFMExp"] = f"{fm['E_U']:.1f}"


    freq_table = pd.read_csv(f"{TABLES}/table3_frequentist.csv")
    for key, name in [("Female", "Female"), ("Minority", "Minority"),
                      ("Disabled", "Disabled"), ("FM", "Female×Minority")]:
        row = freq_table.set_index("Parameter").loc[name]
        macros[f"simCoef{key}"] = f"{row['Estimate']:.3f}"
        macros[f"simP{key}"] = f"{row['p_value']:.4f}"
        macros[f"simPfdr{key}"] = f"{row['p_fdr']:.4f}"

    bayes = pd.read_csv(f"{TABLES}/table4_bayesian.csv", index_col=0)
    macros["simRhatMax"] = f"{pd.to_numeric(bayes['r_hat'], errors='coerce').max():.3f}"
    macros["simPostFM"] = f"{bayes.loc['Female×Minority', 'mean']:.3f}"

    ias_table = pd.concat(
        [pd.read_csv(f"{CACHE}/ias_s{sc}.csv") for sc in range(1, 6)],
        ignore_index=True)
    ias_table.to_csv(f"{TABLES}/table5_ias.csv", index=False)
    for sc in range(1, 6):
        macros[f"simIASsc{sc}"] = f"{ias_table.set_index('Scenario').loc[sc, 'IAS_freq']:.3f}"
    s3 = ias_table.set_index("Scenario").loc[3]
    macros["simCovShare"] = f"{s3['cov_share_of_var_total']*100:.1f}"
    macros["simIASonTotal"] = f"{s3['IAS_on_var_total']:.3f}"

    u = pd.read_csv(f"{TABLES}/table6_union.csv").set_index("Union")
    ratio = u.loc["Naïve sum (no IE)", "G_U"] / u.loc["S1∪S2∪S3 (Any protected)", "G_U"]
    macros["simUnionNaive"] = f"{u.loc['Naïve sum (no IE)', 'G_U']:.1f}"
    macros["simUnionIE"] = f"{u.loc['S1∪S2∪S3 (Any protected)', 'G_U']:.1f}"
    macros["simUnionRatio"] = f"{ratio:.2f}"

    macros["simFMGap"] = f"{fm['G_U']:.1f}"
    macros["simFMGstar"] = f"{fm['G_star']:.2f}"
    macros["simFMGstarBoot"] = f"{fm['G_star_boot']:.2f}"
    macros["simFMObs"] = f"{int(fm['O_U'])}"
    macros["simFMExp"] = f"{fm['E_U']:.1f}"
    macros["simFMSdExact"] = f"{fm['sd_exact']:.2f}"
    macros["simFMSdApprox"] = f"{fm['sd_binomial_approx']:.2f}"

    core.write_macros(os.path.join(_HERE, "results_macros.tex"), macros)
    print(ias_table.to_string(index=False))
    print(f"\nAssembled {len(macros)} macros -> results_macros.tex")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=["frequentist", "nuts", "assemble"],
                    help="run one stage of the study")
    ap.add_argument("--ias", type=int, choices=[1, 2, 3, 4, 5, 6],
                    help="run the IAS stage for one scenario. Scenarios 1-5 "
                         "form the calibration ladder reported in Table 2; "
                         "scenario 6 (confounded but unbiased) is available "
                         "but is not part of that table.")
    args = ap.parse_args()

    if args.ias:
        step_ias(args.ias)
    elif args.step == "frequentist":
        step_frequentist()
    elif args.step == "nuts":
        step_nuts_main()
    elif args.step == "assemble":
        assemble()
    else:
        step_frequentist()
        step_nuts_main()
        for sc in range(1, 6):
            step_ias(sc)
        assemble()
