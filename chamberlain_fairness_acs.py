"""
chamberlain_fairness_acs.py
===========================

Empirical application 1: employment, ACS 2018 1-Year PUMS (California), via
`folktables`.

Thin driver. All estimators live in `chamberlain_core`.

Sample
------
Civilian labour-force participants aged 18-64 (ESR in {1,2,3}). Persons not in
the labour force (ESR in {4,5,6}) and armed forces are excluded, because the
expected-outcome baseline is defined over a common pool of labour-force
participants.

    Z = 1  employed          (ESR 1: at work; ESR 2: job, temporarily absent)
    Z = 0  unemployed        (ESR 3)

Protected attributes
    S1 Female       (SEX == 2)
    S2 Minority     (RAC1P != 1, i.e. non-White alone)
    S3 Disabled     (DIS == 1)

Legitimate predictors
    X1 Education    (SCHL 1-24 ordinal, z-scored)
    X2 Age          (AGEP, z-scored)
    X3 Married      (MAR == 1)
    X4 Native born  (NATIVITY == 1)

    NATIVITY is a contestable designation and the manuscript now says so
    explicitly (Section 9.8). Foreign-born workers face credential-recognition
    and language barriers that are themselves structural, so treating nativity
    as a legitimate determinant of employment access absorbs into the baseline
    a channel another analyst would count as disparity. `--drop-nativity`
    refits without it as a sensitivity check.

Survey weights
    ACS PUMS supplies person weights (PWGTP). The default run is UNWEIGHTED,
    so estimates describe the analysis sample rather than the California
    population. `--weighted` uses PWGTP. Whichever is run, the manuscript
    states which.

Inference
    Frequentist: statsmodels logistic regression.
    Bayesian:    mean-field ADVI (50,000 iterations, 4,000 draws) on the full
                 sample. ADVI has no R-hat; convergence is assessed from the
                 ELBO trajectory, written to tables_acs/elbo.csv. Mean-field VI
                 is known to understate posterior variance, so
                 `--nuts-subsample N` refits a subsample with NUTS as a
                 robustness check.

Outputs -> tables_acs/*.csv, results_macros_acs.tex
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from folktables import ACSDataSource
from sklearn.metrics import roc_auc_score

import chamberlain_core as core

SEED = 42
N_BOOT = 300          # bootstrap resamples; fewer than the simulation, larger n
# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(_HERE, "tables_acs")
os.makedirs(TABLES, exist_ok=True)

PRIOR_SD = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0, "delta": 0.5}


# ---------------------------------------------------------------------------
def load_acs_employment(state: str = "CA", year: str = "2018",
                        keep_weights: bool = True) -> pd.DataFrame:
    """Download and prepare the ACS employment audit sample."""
    print(f"  Downloading ACS {year} 1-Year PUMS for {state} ...")
    source = ACSDataSource(survey_year=year, horizon="1-Year", survey="person")
    raw = source.get_data(states=[state], download=True)
    print(f"  Raw records: {len(raw):,}")

    cols = ["AGEP", "SCHL", "MAR", "ESR", "SEX", "RAC1P", "DIS", "NATIVITY"]
    if keep_weights:
        cols.append("PWGTP")
    for col in cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    mask = raw["AGEP"].between(18, 64) & raw["ESR"].isin([1, 2, 3])
    df = raw[mask].copy().reset_index(drop=True)
    print(f"  After labour-force filter (age 18-64, ESR in {{1,2,3}}): {len(df):,}")

    df["Z"] = df["ESR"].isin([1, 2]).astype(int)
    df["S1"] = (df["SEX"] == 2).astype(int)
    df["S2"] = (df["RAC1P"] != 1).astype(int)
    df["S3"] = (df["DIS"] == 1).astype(int)

    df["SCHL"] = df["SCHL"].fillna(1.0)
    df["MAR_bin"] = (df["MAR"] == 1).astype(float)
    df["NAT_bin"] = (df["NATIVITY"] == 1).astype(float)
    for col in ["SCHL", "AGEP"]:
        df[col] = (df[col] - df[col].mean()) / df[col].std()

    df = df.rename(columns={"SCHL": "X1", "AGEP": "X2",
                            "MAR_bin": "X3", "NAT_bin": "X4"})

    keep = ["S1", "S2", "S3", "X1", "X2", "X3", "X4", "Z"]
    if keep_weights:
        keep.append("PWGTP")
    df = df[keep].dropna().reset_index(drop=True)

    print(f"  Final analysis sample: n = {len(df):,} "
          f"(employment rate Zbar = {df['Z'].mean():.3f})")
    print(f"  Prevalences - Female {df['S1'].mean():.3f}  "
          f"Minority {df['S2'].mean():.3f}  Disabled {df['S3'].mean():.3f}")
    return df


# ---------------------------------------------------------------------------
def fit_bayesian_advi(df: pd.DataFrame, n_vi: int = 50000, n_draws: int = 4000,
                      seed: int = SEED):
    """Mean-field ADVI on the full sample. Returns (idata, approx)."""
    df2 = df.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]

    X = df2[["X1", "X2", "X3", "X4"]].values.astype(float)
    S = df2[["S1", "S2", "S3"]].values.astype(float)
    I = df2[["S1S2", "S1S3", "S2S3"]].values.astype(float)
    Z = df2["Z"].values.astype(int)

    with pm.Model():
        alpha = pm.Normal("alpha", 0, PRIOR_SD["alpha"])
        beta = pm.Normal("beta", 0, PRIOR_SD["beta"], shape=4)
        gamma = pm.Normal("gamma", 0, PRIOR_SD["gamma"], shape=3)
        delta = pm.Normal("delta", 0, PRIOR_SD["delta"], shape=3)
        eta = alpha + pt.dot(X, beta) + pt.dot(S, gamma) + pt.dot(I, delta)
        pm.Bernoulli("Z_obs", logit_p=eta, observed=Z)

        approx = pm.fit(n=n_vi, method="advi", random_seed=seed, progressbar=False)
        idata = approx.sample(draws=n_draws, random_seed=seed)

    hist = np.asarray(approx.hist, dtype=float)
    tail = hist[-max(1, len(hist) // 20):]
    print(f"  ADVI ELBO: first {hist[0]:,.1f} -> final {hist[-1]:,.1f}; "
          f"relative SD over last 5% = {tail.std() / abs(tail.mean()):.2e}")
    pd.DataFrame({"iteration": np.arange(len(hist)), "elbo": hist}) \
        .iloc[::max(1, len(hist) // 2000)] \
        .to_csv(f"{TABLES}/elbo.csv", index=False)
    return idata, approx


def fit_bayesian_nuts(df: pd.DataFrame, n_sub: int, seed: int = SEED):
    """NUTS on a random subsample: a check on mean-field variance shrinkage."""
    sub = df.sample(n=min(n_sub, len(df)), random_state=seed).reset_index(drop=True)
    df2 = sub.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]
    X = df2[["X1", "X2", "X3", "X4"]].values.astype(float)
    S = df2[["S1", "S2", "S3"]].values.astype(float)
    I = df2[["S1S2", "S1S3", "S2S3"]].values.astype(float)
    Z = df2["Z"].values.astype(int)

    with pm.Model():
        alpha = pm.Normal("alpha", 0, PRIOR_SD["alpha"])
        beta = pm.Normal("beta", 0, PRIOR_SD["beta"], shape=4)
        gamma = pm.Normal("gamma", 0, PRIOR_SD["gamma"], shape=3)
        delta = pm.Normal("delta", 0, PRIOR_SD["delta"], shape=3)
        eta = alpha + pt.dot(X, beta) + pt.dot(S, gamma) + pt.dot(I, delta)
        pm.Bernoulli("Z_obs", logit_p=eta, observed=Z)
        idata = pm.sample(draws=1000, tune=1000, chains=4, random_seed=seed,
                          target_accept=0.90, progressbar=False)
    return idata, sub


def posterior_arrays(idata) -> dict:
    p = idata.posterior
    return {"alpha": p["alpha"].values.reshape(-1),
            "beta": p["beta"].values.reshape(-1, 4),
            "gamma": p["gamma"].values.reshape(-1, 3),
            "delta": p["delta"].values.reshape(-1, 3)}


def summarise_frequentist(result) -> pd.DataFrame:
    params, conf, pvals = result.params, result.conf_int(), result.pvalues
    rows = [{"Parameter": name,
             "Estimate": round(params[i], 3),
             "SE": round(result.bse[i], 4),
             "OR": round(np.exp(params[i]), 2),
             "CI_lo": round(np.exp(conf[i, 0]), 2),
             "CI_hi": round(np.exp(conf[i, 1]), 2),
             "p_value": round(pvals[i], 4)}
            for i, name in enumerate(core.STRUCTURAL_NAMES)]
    out = pd.DataFrame(rows)
    prot = out["Parameter"].isin(core.STRUCTURAL_NAMES[5:])
    out.loc[prot, "p_fdr"] = np.round(core.fdr_bh(out.loc[prot, "p_value"].values), 4)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", default="CA")
    ap.add_argument("--year", default="2018")
    ap.add_argument("--weighted", action="store_true",
                    help="use ACS person weights (PWGTP)")
    ap.add_argument("--drop-nativity", action="store_true",
                    help="sensitivity: refit without the nativity predictor")
    ap.add_argument("--nuts-subsample", type=int, default=0,
                    help="also fit NUTS on a subsample of this size")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 68)
    print("Expected-outcome baseline framework - ACS employment application")
    print(f"ACS {args.year} 1-Year PUMS | {args.state} | seed {SEED} | "
          f"{'weighted (PWGTP)' if args.weighted else 'UNWEIGHTED'}")
    print("=" * 68)

    macros: dict[str, object] = {}

    df = load_acs_employment(args.state, args.year)
    w = df["PWGTP"].values.astype(float) if args.weighted else None
    x_cols = ["X1", "X2", "X3"] if args.drop_nativity else ["X1", "X2", "X3", "X4"]
    if args.drop_nativity:
        print("  SENSITIVITY: nativity (X4) excluded from the baseline")

    macros["acsN"] = f"{len(df):,}"
    macros["acsZRate"] = f"{df['Z'].mean():.3f}"
    macros["acsWeighted"] = "weighted" if args.weighted else "unweighted"

    print("\nFitting the expected-outcome baseline ...")
    _, pi0 = core.fit_baseline(df, x_cols=x_cols)
    print(f"  baseline AUC = {roc_auc_score(df['Z'], pi0):.3f}")

    print("\nSubgroup metrics (exact Poisson-binomial SD, FDR, bootstrap) ...")
    gm = core.group_metrics(df, pi0, weights=w, n_boot=N_BOOT, seed=SEED,
                            x_cols=x_cols)
    print(gm[["Subgroup", "n", "O_U", "E_U", "G_U", "G_star", "p_value",
              "p_fdr", "G_star_boot"]].to_string(index=False))
    macros["acsDisabledGstar"] = \
        f"{gm.set_index('Subgroup').loc['Disabled (S3)', 'G_star']:.2f}"

    print("\nFrequentist structural model ...")
    fit, df2 = core.fit_structural(df)
    freq = summarise_frequentist(fit)
    print(freq.to_string(index=False))

    print("\nBayesian structural model (mean-field ADVI) ...")
    idata, _ = fit_bayesian_advi(df, seed=SEED)
    bayes = core.posterior_summary(idata, ci_prob=core.CI_PROB)
    print(bayes.to_string())
    gap = float(np.max(np.abs(bayes["mean"].values - np.asarray(fit.params))))
    print(f"  max |frequentist - ADVI posterior mean| = {gap:.4f} log-odds")
    macros["acsFreqBayesGap"] = f"{gap:.4f}"

    if args.nuts_subsample:
        print(f"\nRobustness: NUTS on a subsample of {args.nuts_subsample:,} ...")
        idata_n, _ = fit_bayesian_nuts(df, args.nuts_subsample, seed=SEED)
        bn = core.posterior_summary(idata_n, ci_prob=core.CI_PROB)
        ratio = (bn["sd"] / bayes["sd"]).round(2)
        comp = pd.DataFrame({"advi_sd": bayes["sd"], "nuts_sd": bn["sd"],
                             "nuts_over_advi": ratio})
        comp.to_csv(f"{TABLES}/table7_advi_vs_nuts.csv")
        print(comp.to_string())
        macros["acsVIShrinkage"] = f"{float(ratio.median()):.2f}"

    print("\nIAS ...")
    ias = core.compute_ias(df2, params=np.asarray(fit.params),
                           posterior=posterior_arrays(idata))
    lo, hi = core.equal_tailed_interval(ias["ias_post"], core.CI_PROB)
    print(f"  IAS (frequentist)  = {ias['ias_freq']:.4f}")
    print(f"  IAS posterior mean = {np.mean(ias['ias_post']):.4f} "
          f"[{lo:.4f}, {hi:.4f}] ({int(core.CI_PROB*100)}% equal-tailed)")
    print(f"  covariance term    = {ias['freq_cov_term']:+.4f} "
          f"({ias['freq_cov_share_of_total']*100:+.1f}% of Var(eta))")
    macros["acsIAS"] = f"{ias['ias_freq']:.3f}"
    macros["acsCovShare"] = f"{ias['freq_cov_share_of_total']*100:.1f}"

    print("\nInclusion-exclusion union metrics ...")
    union = core.union_metrics_ie(df, pi0, weights=w)
    print(union.to_string(index=False))
    u = union.set_index("Union")
    ratio = u.loc["Naïve sum (no IE)", "G_U"] / u.loc["S1∪S2∪S3 (Any protected)", "G_U"]
    macros["acsUnionRatio"] = f"{ratio:.2f}"

    suffix = ("_weighted" if args.weighted else "") + \
             ("_nonativity" if args.drop_nativity else "")
    df.describe().T.to_csv(f"{TABLES}/table1_summary{suffix}.csv")
    gm.to_csv(f"{TABLES}/table2_obs_exp{suffix}.csv", index=False)
    freq.to_csv(f"{TABLES}/table3_frequentist{suffix}.csv", index=False)
    bayes.to_csv(f"{TABLES}/table4_bayesian{suffix}.csv")
    pd.DataFrame([{
        "Dataset": f"ACS Employment ({args.state}, {args.year})",
        "N_full": len(df),
        "weighted": args.weighted,
        "IAS_freq": round(ias["ias_freq"], 4),
        "IAS_post_mean": round(float(np.mean(ias["ias_post"])), 4),
        "IAS_post_eti_lo": round(lo, 4),
        "IAS_post_eti_hi": round(hi, 4),
        "var_M": round(ias["freq_var_M"], 4),
        "var_I": round(ias["freq_var_I"], 4),
        "cov_term": round(ias["freq_cov_term"], 4),
        "IAS_on_var_total": round(ias["freq_ias_on_total"], 4),
        "cov_share_of_var_total": round(ias["freq_cov_share_of_total"], 4),
    }]).to_csv(f"{TABLES}/table5_ias{suffix}.csv", index=False)
    union.to_csv(f"{TABLES}/table6_union{suffix}.csv", index=False)
    core.write_macros(os.path.join(_HERE, f"results_macros_acs{suffix}.tex"), macros)

    print(f"\nDone in {time.time() - t0:.0f}s. Tables -> {TABLES}/")


if __name__ == "__main__":
    main()
