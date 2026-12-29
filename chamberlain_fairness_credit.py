"""
chamberlain_fairness_credit.py
==============================

Empirical application 2: a credit-scoring proxy. ACS 2018 1-Year PUMS
(California), outcome Z = 1 if total personal income exceeds $50,000.

Thin driver. All estimators live in `chamberlain_core`.

Samples
-------
    default        employed civilians (ESR in {1,2}), aged 18-64, PINCP > 0
    --acsincome    canonical folktables ACSIncome task (Ding et al., 2021):
                   AGEP > 16, PINCP > 100, WKHP > 0, PWGTP >= 1, with the
                   benchmark target PINCP > 50,000. This is the sample used in
                   the revised manuscript (Section 8.4). The legitimate
                   predictors, protected attributes and priors are unchanged.

Selection problem in the default sample
---------------------------------------

This is NOT the employment audit's sample. That one covers the whole civilian
labour force, employed and unemployed. This one conditions on being employed --
which is the very outcome the employment audit shows is unequally distributed
across the same three protected groups (disabled G* = -25.0 there).

Conditioning on a variable that is itself disparate induces selection, and the
direction is predictable: the most disadvantaged members of each protected
group are disproportionately absent from this sample, because they are the ones
who are not employed. The estimates below are therefore conditional on
employment and understate population-level disparity in income. The manuscript
states this in Section 8.4 rather than leaving a reviewer to find it, and
`--include-unemployed` runs the alternative sample (zero income counted as
below threshold) as a sensitivity check.

Protected attributes
    S1 Female (SEX == 2), S2 Minority (RAC1P != 1), S3 Disabled (DIS == 1)

Legitimate predictors
    X1 Education (SCHL, z-scored)
    X2 Age (AGEP, z-scored)
    X3 Hours worked per week (WKHP, z-scored)
    X4 Married (MAR == 1)

    WKHP is a contestable designation. Hours worked reflects labour-supply
    choices an income model would legitimately use, but it is also a channel of
    structural disadvantage: sector segregation, caring responsibilities and
    disability all constrain available hours. Treating it as legitimate
    absorbs that channel into the baseline. The manuscript discusses this in
    Section 9.8, and `--drop-hours` refits without it.

Survey weights
    Default is UNWEIGHTED; `--weighted` uses PWGTP.

Outputs -> tables_credit/*{suffix}.csv, elbo{suffix}.csv and
results_macros_credit{suffix}.tex, where {suffix} records the options used
(e.g. "_acsincome"), so runs with different options never overwrite each other.

Usage
    python chamberlain_fairness_credit.py --acsincome    # manuscript Section 8.4
    python chamberlain_fairness_credit.py                # employed 18-64 sample
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from folktables import ACSDataSource
from sklearn.metrics import roc_auc_score

import chamberlain_core as core

SEED = 42
INCOME_THRESH = 50_000
N_BOOT = 300
# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(_HERE, "tables_credit")
os.makedirs(TABLES, exist_ok=True)

PRIOR_SD = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0, "delta": 1.0}  # revised default, Appendix C

# Row labels for this application's coefficients. `core.STRUCTURAL_NAMES` holds
# the simulation study's labels (Experience, Test score, Interview), which
# describe different variables from the X2-X4 used here.
PARAM_NAMES = (["Intercept", "Education", "Age", "Hours worked", "Married"]
               + core.STRUCTURAL_NAMES[5:])


# ---------------------------------------------------------------------------
def load_acs_income(state: str = "CA", year: str = "2018",
                    include_unemployed: bool = False,
                    keep_weights: bool = True,
                    acsincome: bool = False) -> pd.DataFrame:
    """Prepare the income audit sample. See the module docstring on selection."""
    print(f"  Loading ACS {year} 1-Year PUMS for {state} ...")
    source = ACSDataSource(survey_year=year, horizon="1-Year", survey="person")
    raw = source.get_data(states=[state], download=True)
    print(f"  Raw records: {len(raw):,}")

    cols = ["AGEP", "SCHL", "MAR", "ESR", "SEX", "RAC1P", "DIS", "WKHP", "PINCP"]
    if keep_weights or acsincome:
        cols.append("PWGTP")
    for col in cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    if acsincome:
        # Canonical ACSIncome task (Ding et al., 2021): folktables adult_filter
        # (AGEP > 16, PINCP > 100, WKHP > 0, PWGTP >= 1) and target
        # PINCP > 50,000. Sample and outcome follow the benchmark exactly; the
        # legitimate-predictor set is kept at the four used throughout the
        # paper so the structural model is unchanged.
        mask = (raw["AGEP"].gt(16) & raw["PINCP"].gt(100)
                & raw["WKHP"].gt(0) & raw["PWGTP"].ge(1))
        note = "canonical ACSIncome filter (AGEP>16, PINCP>100, WKHP>0, PWGTP>=1)"
    elif include_unemployed:
        # Sensitivity: whole civilian labour force; the unemployed simply fall
        # below the threshold. Removes the employment-conditioning selection.
        mask = raw["AGEP"].between(18, 64) & raw["ESR"].isin([1, 2, 3])
        note = "labour force (employed + unemployed), age 18-64"
    else:
        mask = (raw["AGEP"].between(18, 64)
                & raw["ESR"].isin([1, 2])
                & raw["PINCP"].gt(0))
        note = "employed, age 18-64, PINCP > 0"
    df = raw[mask].copy().reset_index(drop=True)
    print(f"  After filter ({note}): {len(df):,}")

    df["PINCP"] = df["PINCP"].fillna(0.0)
    df["Z"] = (df["PINCP"] > INCOME_THRESH).astype(int)

    df["S1"] = (df["SEX"] == 2).astype(int)
    df["S2"] = (df["RAC1P"] != 1).astype(int)
    df["S3"] = (df["DIS"] == 1).astype(int)

    df["SCHL"] = df["SCHL"].fillna(1.0)
    df["WKHP"] = df["WKHP"].fillna(0.0 if include_unemployed
                                   else df["WKHP"].median())
    df["MAR_bin"] = (df["MAR"] == 1).astype(float)
    for col in ["SCHL", "AGEP", "WKHP"]:
        df[col] = (df[col] - df[col].mean()) / df[col].std()

    df = df.rename(columns={"SCHL": "X1", "AGEP": "X2",
                            "WKHP": "X3", "MAR_bin": "X4"})

    keep = ["S1", "S2", "S3", "X1", "X2", "X3", "X4", "Z"]
    if keep_weights:
        keep.append("PWGTP")
    df = df[keep].dropna().reset_index(drop=True)

    print(f"  Final sample: n = {len(df):,} "
          f"(above-threshold rate Zbar = {df['Z'].mean():.3f})")
    return df


# ---------------------------------------------------------------------------
def fit_bayesian_advi(df: pd.DataFrame, n_vi: int = 50000, n_draws: int = 4000,
                      seed: int = SEED, suffix: str = ""):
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
        .to_csv(f"{TABLES}/elbo{suffix}.csv", index=False)
    return idata, approx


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
            for i, name in enumerate(PARAM_NAMES)]
    out = pd.DataFrame(rows)
    prot = out["Parameter"].isin(PARAM_NAMES[5:])
    out.loc[prot, "p_fdr"] = np.round(core.fdr_bh(out.loc[prot, "p_value"].values), 4)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", default="CA")
    ap.add_argument("--year", default="2018")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--drop-hours", action="store_true",
                    help="sensitivity: refit without hours worked (X3)")
    ap.add_argument("--acsincome", action="store_true",
                    help="use the canonical folktables ACSIncome sample and "
                         "target (Ding et al., 2021) instead of employed 18-64")
    ap.add_argument("--include-unemployed", action="store_true",
                    help="sensitivity: whole labour force, removing the "
                         "employment-conditioning selection")
    args = ap.parse_args()

    # Subgroup and parameter labels contain non-ASCII symbols (the intersection,
    # union and multiplication signs). On Windows, stdout defaults to cp1252
    # whenever it is redirected or piped, and printing them raises
    # UnicodeEncodeError part-way through the run.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.time()
    print("=" * 68)
    print("Expected-outcome baseline framework - ACS income (credit proxy)")
    print(f"ACS {args.year} 1-Year PUMS | {args.state} | threshold "
          f"${INCOME_THRESH:,} | seed {SEED} | "
          f"{'weighted' if args.weighted else 'UNWEIGHTED'}")
    print("=" * 68)

    macros: dict[str, object] = {}
    # Output-file suffix, fixed up front so every file of this run shares it.
    suffix = (("_acsincome" if args.acsincome else "")
              + ("_weighted" if args.weighted else "")
              + ("_nohours" if args.drop_hours else "")
              + ("_labourforce" if args.include_unemployed else ""))

    df = load_acs_income(args.state, args.year,
                         include_unemployed=args.include_unemployed,
                         acsincome=args.acsincome)
    w = df["PWGTP"].values.astype(float) if args.weighted else None
    x_cols = ["X1", "X2", "X4"] if args.drop_hours else ["X1", "X2", "X3", "X4"]
    if args.drop_hours:
        print("  SENSITIVITY: hours worked (X3) excluded from the baseline")

    macros["creditN"] = f"{len(df):,}"
    macros["creditZRate"] = f"{df['Z'].mean():.3f}"
    macros["creditSample"] = ("ACSIncome" if args.acsincome else
                              "labour force" if args.include_unemployed
                              else "employed only")

    print("\nFitting the expected-outcome baseline ...")
    _, pi0 = core.fit_baseline(df, x_cols=x_cols)
    print(f"  baseline AUC = {roc_auc_score(df['Z'], pi0):.3f}")

    print("\nSubgroup metrics (exact Poisson-binomial SD, FDR, bootstrap) ...")
    gm = core.group_metrics(df, pi0, weights=w, n_boot=N_BOOT, seed=SEED,
                            x_cols=x_cols)
    print(gm[["Subgroup", "n", "O_U", "E_U", "G_U", "G_star", "p_value",
              "p_fdr", "G_star_boot"]].to_string(index=False))
    macros["creditFemaleGstar"] = \
        f"{gm.set_index('Subgroup').loc['Female (S1)', 'G_star']:.2f}"

    print("\nFrequentist structural model ...")
    fit, df2 = core.fit_structural(df)
    freq = summarise_frequentist(fit)
    print(freq.to_string(index=False))
    fr = freq.set_index("Parameter")
    macros["creditGammaFemale"] = f"{fr.loc['Female', 'Estimate']:.3f}"
    macros["creditDeltaFM"] = f"{fr.loc['Female×Minority', 'Estimate']:.3f}"

    print("\nBayesian structural model (mean-field ADVI) ...")
    idata, _ = fit_bayesian_advi(df, seed=SEED, suffix=suffix)
    bayes = core.posterior_summary(idata, ci_prob=core.CI_PROB,
                                   names=PARAM_NAMES)
    print(bayes.to_string())

    print("\nIAS ...")
    ias = core.compute_ias(df2, params=np.asarray(fit.params),
                           posterior=posterior_arrays(idata))
    lo, hi = core.equal_tailed_interval(ias["ias_post"], core.CI_PROB)
    print(f"  IAS (frequentist)  = {ias['ias_freq']:.4f}")
    print(f"  IAS posterior mean = {np.mean(ias['ias_post']):.4f} "
          f"[{lo:.4f}, {hi:.4f}] ({int(core.CI_PROB*100)}% equal-tailed)")
    print(f"  covariance term    = {ias['freq_cov_term']:+.4f} "
          f"({ias['freq_cov_share_of_total']*100:+.1f}% of Var(eta))")
    macros["creditIAS"] = f"{ias['ias_freq']:.3f}"
    macros["creditCovShare"] = f"{ias['freq_cov_share_of_total']*100:.1f}"

    print("\nInclusion-exclusion union metrics ...")
    union = core.union_metrics_ie(df, pi0, weights=w)
    print(union.to_string(index=False))
    u = union.set_index("Union")
    ratio = u.loc["Naïve sum (no IE)", "G_U"] / u.loc["S1∪S2∪S3 (Any protected)", "G_U"]
    macros["creditUnionRatio"] = f"{ratio:.2f}"

    df.describe().T.to_csv(f"{TABLES}/table1_summary{suffix}.csv")
    gm.to_csv(f"{TABLES}/table2_obs_exp{suffix}.csv", index=False)
    freq.to_csv(f"{TABLES}/table3_frequentist{suffix}.csv", index=False)
    bayes.to_csv(f"{TABLES}/table4_bayesian{suffix}.csv")
    pd.DataFrame([{
        "Dataset": f"ACS Income > ${INCOME_THRESH:,} ({args.state}, {args.year})",
        "N_full": len(df),
        "weighted": args.weighted,
        "sample": macros["creditSample"],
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
    core.write_macros(os.path.join(_HERE, f"results_macros_credit{suffix}.tex"), macros)

    print(f"\nDone in {time.time() - t0:.0f}s. Tables -> {TABLES}/")


if __name__ == "__main__":
    main()
