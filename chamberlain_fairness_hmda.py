"""
chamberlain_fairness_hmda.py
============================

Empirical application 3 (added at Revision 1, at Reviewer 1's request): the
HMDA mortgage-lending benchmark analysed by Agarwal, Muckley & Neelakantan
(2023) and Babaei, Giudici & Neelakantan (2025).

Data
    2025 HMDA Loan/Application Register (combined modified LAR, public),
    filtered to Georgia. The filter is applied with `--lar` on the full
    pipe-delimited national file, or a pre-filtered extract is read directly
    with `--extract`.

Sample
    Conventional (loan_type 1), home purchase (loan_purpose 1), principal
    residence (occupancy_type 1), first lien, single unit, not a reverse
    mortgage, not open-end, not business purpose, decided applications
    (action_taken 1, 2 or 3). Applicants recorded as White or Black
    (applicant_race_1 in {5, 3}), sex recorded as male or female, and
    non-exempt income, loan amount, debt-to-income and combined LTV.

Audit outcome
    Z = 1 if the application was approved (action_taken 1 or 2), 0 if denied.

Protected attributes
    S1 Female (applicant_sex == 2)
    S2 Black (applicant_race_1 == 3; reference group White)
    S3 Aged 62 or over (applicant_age_above_62 == "Yes")

    HMDA does not record disability, so the third axis is age, which is a
    protected characteristic under the Equal Credit Opportunity Act.

Legitimate predictors (all z-scored)
    X1 log applicant income      X2 log loan amount
    X3 debt-to-income ratio      X4 combined loan-to-value ratio

    Public HMDA carries no credit score. Any part of a creditworthiness
    difference not captured by income, DTI and CLTV is therefore absorbed into
    the protected-group terms, and the structural estimates are upper bounds on
    direct differential treatment. This is the standard caveat in the HMDA
    literature (Agarwal et al., 2023) and the manuscript states it.

Bayesian layer
    Laplace (Gaussian) approximation at the posterior mode with the revised
    default priors alpha ~ N(0, 2^2), beta ~ N(0, 1^2), gamma ~ N(0, 1^2),
    delta ~ N(0, 1^2). At n ~ 50,000 the posterior is very close to Gaussian,
    and the approximation removes the PyMC dependency for this script.

Outputs -> tables_hmda/*.csv, results_macros_hmda.tex
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import chamberlain_core as core
import chamberlain_comparators as cmp

SEED = 42
N_BOOT = 300
N_DRAWS = 4000
STATE = "GA"
PRIOR_SD = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0, "delta": 1.0}

_HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(_HERE, "tables_hmda")
os.makedirs(TABLES, exist_ok=True)

#: LAR column positions (1-based) used by the state filter.
LAR_FIELDS = {"action_taken": 9, "loan_amount": 8, "income": 45, "dti": 63,
              "cltv": 64, "race1": 25, "sex": 37, "age62": 42}

DTI_MAP = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0,
           "50%-60%": 55.0, ">60%": 65.0}


# ---------------------------------------------------------------------------
# Columns kept from the national LAR, as (short name, LAR field). county and
# lei are used by the clustering analyses (chamberlain_hmda_cluster_sensitivity.py,
# chamberlain_hmda_bayes_county_effects.py); the rest are descriptive.
LAR_COLUMNS = [
    ("action_taken", "action_taken"), ("loan_amount", "loan_amount"),
    ("income", "income"), ("dti", "debt_to_income_ratio"),
    ("cltv", "combined_loan_to_value_ratio"), ("loan_term", "loan_term"),
    ("property_value", "property_value"), ("eth1", "applicant_ethnicity_1"),
    ("race1", "applicant_race_1"), ("sex", "applicant_sex"),
    ("age", "applicant_age"), ("age62", "applicant_age_above_62"),
    ("co_sex", "co_applicant_sex"), ("lei", "lei"), ("county", "county_code"),
    ("aus1", "aus_1"), ("preapproval", "preapproval"),
]


def filter_lar(lar_path: str, state: str = STATE) -> pd.DataFrame:
    """Stream the national LAR and keep the audit sample for one state."""
    keep = []
    with open(lar_path, encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("|")
        ix = {h: i for i, h in enumerate(header)}
        for line in fh:
            f = line.rstrip("\n").split("|")
            if (f[ix["state_code"]] == state and f[ix["loan_type"]] == "1"
                    and f[ix["loan_purpose"]] == "1"
                    and f[ix["occupancy_type"]] == "1"
                    and f[ix["lien_status"]] == "1"
                    and f[ix["total_units"]] == "1"
                    and f[ix["open_end_line_of_credit"]] == "2"
                    and f[ix["business_or_commercial_purpose"]] == "2"
                    and f[ix["action_taken"]] in ("1", "2", "3")):
                keep.append({k: f[ix[c]] for k, c in LAR_COLUMNS})
    return pd.DataFrame(keep, columns=[k for k, _ in LAR_COLUMNS])


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Map the LAR fields onto the framework's Z, S1-S3, X1-X4."""
    d = raw.copy()
    flow = {"decided applications": len(d)}

    d = d[d["race1"].astype(str).isin(["3", "5"])]
    flow["race recorded White or Black"] = len(d)
    d = d[d["sex"].astype(str).isin(["1", "2"])]
    flow["sex recorded male or female"] = len(d)
    d = d[d["age62"].isin(["Yes", "No"])]
    flow["age recorded"] = len(d)

    def num(s):
        return pd.to_numeric(s, errors="coerce")

    d["inc"] = num(d["income"])
    d["amt"] = num(d["loan_amount"])
    dti = d["dti"].astype(str).map(DTI_MAP)
    d["dti_n"] = dti.fillna(num(d["dti"]))
    d["cltv_n"] = num(d["cltv"])
    d = d[(d["inc"] > 0) & (d["amt"] > 0) & d["dti_n"].notna()
          & d["cltv_n"].between(1, 200)]
    flow["non-exempt income, amount, DTI, CLTV"] = len(d)

    out = pd.DataFrame({
        "Z": d["action_taken"].astype(str).isin(["1", "2"]).astype(int).values,
        "S1": (d["sex"].astype(str) == "2").astype(int).values,
        "S2": (d["race1"].astype(str) == "3").astype(int).values,
        "S3": (d["age62"] == "Yes").astype(int).values,
        "X1": np.log(d["inc"].values),
        "X2": np.log(d["amt"].values),
        "X3": d["dti_n"].values.astype(float),
        "X4": d["cltv_n"].values.astype(float),
    })
    for c in ["X1", "X2", "X3", "X4"]:
        out[c] = (out[c] - out[c].mean()) / out[c].std()
    return out.reset_index(drop=True), flow


# ---------------------------------------------------------------------------
def laplace_posterior(df: pd.DataFrame, n_draws: int = N_DRAWS,
                      seed: int = SEED) -> dict:
    """Gaussian approximation to the structural-model posterior at its mode."""
    d2 = df.copy()
    d2["S1S2"], d2["S1S3"], d2["S2S3"] = d2.S1 * d2.S2, d2.S1 * d2.S3, d2.S2 * d2.S3
    X = np.column_stack([np.ones(len(d2)), d2[core.STRUCTURAL_COLS].values.astype(float)])
    y = d2["Z"].values.astype(float)
    sd = np.array([PRIOR_SD["alpha"]] + [PRIOR_SD["beta"]] * 4
                  + [PRIOR_SD["gamma"]] * 3 + [PRIOR_SD["delta"]] * 3)
    P = np.diag(1.0 / sd ** 2)
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ b)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, X.T @ (y - p) - P @ b)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ b)))
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]) + P)
    draws = np.random.default_rng(seed).multivariate_normal(b, cov, size=n_draws)
    return {"mode": b, "cov": cov,
            "alpha": draws[:, 0], "beta": draws[:, 1:5],
            "gamma": draws[:, 5:8], "delta": draws[:, 8:11]}


def posterior_table(post: dict) -> pd.DataFrame:
    lo_q, hi_q = 2.5, 97.5
    allp = np.column_stack([post["alpha"], post["beta"], post["gamma"], post["delta"]])
    names = ["Intercept", "Log income", "Log loan amount", "DTI", "CLTV",
             "Female", "Black", "Age 62+", "Female×Black", "Female×Age 62+",
             "Black×Age 62+"]
    return pd.DataFrame({
        "Parameter": names,
        "mean": np.round(allp.mean(0), 3),
        "sd": np.round(allp.std(0, ddof=1), 3),
        "ci_95_lo": np.round(np.percentile(allp, lo_q, 0), 3),
        "ci_95_hi": np.round(np.percentile(allp, hi_q, 0), 3),
        "P(<0)": np.round((allp < 0).mean(0), 4),
    })


HMDA_NAMES = ["Intercept", "Log income", "Log loan amount", "DTI", "CLTV",
              "Female", "Black", "Age 62+", "Female×Black", "Female×Age 62+",
              "Black×Age 62+"]
GROUP_RENAME = {"Female (S1)": "Female (S1)", "Minority (S2)": "Black (S2)",
                "Disabled (S3)": "Age 62+ (S3)", "Female ∩ Minority": "Female ∩ Black",
                "Female ∩ Disabled": "Female ∩ Age 62+",
                "Minority ∩ Disabled": "Black ∩ Age 62+",
                "F ∩ M ∩ D": "Female ∩ Black ∩ Age 62+"}


def frequentist_table(fit) -> pd.DataFrame:
    conf = fit.conf_int()
    out = pd.DataFrame({
        "Parameter": HMDA_NAMES,
        "Estimate": np.round(fit.params, 3),
        "SE": np.round(fit.bse, 4),
        "OR": np.round(np.exp(fit.params), 3),
        "CI_lo": np.round(np.exp(conf[:, 0]), 3),
        "CI_hi": np.round(np.exp(conf[:, 1]), 3),
        "p_value": fit.pvalues,
    })
    prot = out.index >= 5
    out.loc[prot, "p_fdr"] = core.fdr_bh(out.loc[prot, "p_value"].values)
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--lar", help="national pipe-delimited combined MLAR file")
    src.add_argument("--extract", help="pre-filtered state extract (.psv)")
    ap.add_argument("--state", default=STATE)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--save-extract", metavar="PATH",
                    help="with --lar, also write the filtered state extract (.psv) "
                         "used by the clustering scripts, e.g. data/hmda_ga_2025_filtered.psv")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 68)
    print(f"Expected-outcome baseline framework - HMDA 2025 | {args.state} | seed {SEED}")
    print("=" * 68)

    raw = (filter_lar(args.lar, args.state) if args.lar
           else pd.read_csv(args.extract, sep="|", dtype=str))
    if args.lar and args.save_extract:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_extract)), exist_ok=True)
        raw.to_csv(args.save_extract, sep="|", index=False)
        print(f"  wrote extract -> {args.save_extract} ({len(raw):,} rows)")
    df, flow = prepare(raw)
    for k, v in flow.items():
        print(f"  {k:<40s} {v:>8,}")
    pd.DataFrame(list(flow.items()), columns=["Step", "n"]).to_csv(
        f"{TABLES}/table0_sample_flow.csv", index=False)
    print(f"  approval rate = {df.Z.mean():.3f}; female {df.S1.mean():.3f}; "
          f"Black {df.S2.mean():.3f}; age 62+ {df.S3.mean():.3f}")

    macros: dict[str, object] = {"hmdaN": f"{len(df):,}",
                                 "hmdaZRate": f"{df.Z.mean():.3f}"}

    # 1. Expected-outcome baseline and subgroup metrics
    _, pi0 = core.fit_baseline(df)
    auc = roc_auc_score(df.Z, pi0)
    macros["hmdaAUC"] = f"{auc:.3f}"
    gm = core.group_metrics(df, pi0, n_boot=args.n_boot, seed=SEED)
    gm["Subgroup"] = gm["Subgroup"].map(GROUP_RENAME)
    print(f"\nBaseline AUC = {auc:.3f}")
    print(gm[["Subgroup", "n", "O_U", "E_U", "G_U", "G_star", "p_fdr",
              "G_star_boot", "Delta_U"]].to_string(index=False))

    # 2. Structural model
    fit, df2 = core.fit_structural(df)
    freq = frequentist_table(fit)
    print("\n", freq.to_string(index=False))

    # 3. Bayesian layer (Laplace) and IAS
    post = laplace_posterior(df)
    bayes = posterior_table(post)
    ias = core.compute_ias(df2, params=np.asarray(fit.params), posterior=post)
    lo, hi = core.equal_tailed_interval(ias["ias_post"])
    print(f"\nIAS freq {ias['ias_freq']:.4f}; posterior {np.mean(ias['ias_post']):.4f} "
          f"[{lo:.4f}, {hi:.4f}]; cov share {ias['freq_cov_share_of_total']*100:+.1f}%")

    # 4. Union metrics
    union = core.union_metrics_ie(df, pi0)
    u = union.set_index("Union")
    union["Union"] = (union["Union"].str.replace("Minority", "Black")
                      .str.replace("Disabled", "Age 62+"))
    ratio = u.loc["Naïve sum (no IE)", "G_U"] / u.loc["S1∪S2∪S3 (Any protected)", "G_U"]

    # 5. Comparators: parity, PSM, Shapley, LRT, Savage-Dickey BF
    comp = cmp.compare_all(df, "HMDA GA 2025", posterior=post,
                           prior_sd={"gamma": PRIOR_SD["gamma"],
                                     "delta": PRIOR_SD["delta"]}, seed=SEED)
    lab = {"Female": "Female", "Minority": "Black", "Disabled": "Age 62+"}
    h2h = comp["head_to_head"].copy()
    h2h["Group"] = h2h["Group"].map(lab)
    par = comp["parity"].copy()
    par["Group"] = par["Group"].map(lab)
    psm = comp["psm"].copy()
    psm["group"] = psm["group"].map(lab)
    lrt, bf, shap = comp["lrt"], comp["bayes_factor"], comp["shapley"]
    print("\n", par.to_string(index=False))
    print("\n", psm.to_string(index=False))
    print("\n", h2h.to_string(index=False))
    print("\nLRT", lrt)
    print("BF", bf)
    print("Shapley identity share", shap["shapley_identity_share"], "IAS", shap["ias"])

    # Outputs
    gm.to_csv(f"{TABLES}/table2_obs_exp.csv", index=False)
    freq.to_csv(f"{TABLES}/table3_frequentist.csv", index=False)
    bayes.to_csv(f"{TABLES}/table4_bayesian_laplace.csv", index=False)
    pd.DataFrame([{
        "Dataset": f"HMDA 2025 ({args.state}) approval",
        "N": len(df), "IAS_freq": round(ias["ias_freq"], 4),
        "IAS_post_mean": round(float(np.mean(ias["ias_post"])), 4),
        "IAS_post_eti_lo": round(lo, 4), "IAS_post_eti_hi": round(hi, 4),
        "cov_share_of_var_total": round(ias["freq_cov_share_of_total"], 4),
    }]).to_csv(f"{TABLES}/table5_ias.csv", index=False)
    union.to_csv(f"{TABLES}/table6_union.csv", index=False)
    par.to_csv(f"{TABLES}/table7_parity.csv", index=False)
    psm.to_csv(f"{TABLES}/table8_psm.csv", index=False)
    h2h.to_csv(f"{TABLES}/table9_head_to_head.csv", index=False)
    pd.DataFrame([{**lrt, **bf, "shapley_identity_share": shap["shapley_identity_share"],
                   "ias_freq": shap["ias"]}]).to_csv(
        f"{TABLES}/table10_global_tests.csv", index=False)
    shap["per_feature"].assign(Feature=lambda t: t["Feature"].replace({
        "Education": "Log income", "Experience": "Log loan amount",
        "Test score": "DTI", "Interview": "CLTV", "Minority": "Black",
        "Disabled": "Age 62+", "Female×Minority": "Female×Black",
        "Female×Disabled": "Female×Age 62+", "Minority×Disabled": "Black×Age 62+"})
    ).to_csv(f"{TABLES}/table11_shapley_per_feature.csv", index=False)

    fr = freq.set_index("Parameter")
    g = gm.set_index("Subgroup")
    macros.update({
        "hmdaIAS": f"{ias['ias_freq']:.3f}",
        "hmdaUnionRatio": f"{ratio:.2f}",
        "hmdaLR": f"{lrt['LR_statistic']:.1f}",
        "hmdaLogBF": f"{bf['log10_BF01']:.2f}",
        "hmdaGammaBlack": f"{fr.loc['Black', 'Estimate']:.3f}",
        "hmdaORBlack": f"{fr.loc['Black', 'OR']:.2f}",
        "hmdaGstarBlack": f"{g.loc['Black (S2)', 'G_star']:.2f}",
    })
    core.write_macros(os.path.join(_HERE, "results_macros_hmda.tex"), macros)
    print(f"\nDone in {time.time() - t0:.0f}s. Tables -> {TABLES}/")


if __name__ == "__main__":
    main()
