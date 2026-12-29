"""
chamberlain_revision_tables.py
==============================

Produces every table introduced in the revision, from one entry point, so the
new material is as reproducible as the original.

Tables
------
R1  Method comparison on a confounded but unbiased system (Scenario 6).
    The headline result: a decision rule that uses only legitimate predictors,
    applied to a population where those predictors differ by group. There is no
    structural bias to find, by construction.

R2  False-positive rates of each method across 300 bias-free datasets.

R3  Head-to-head disparity estimates on the primary bias scenario, so the
    methods can be compared where there *is* something to find.

R4  Likelihood ratio test and information criteria across all scenarios.

R5  Shapley attribution against the IAS, with the covariance decomposition
    that explains when they differ.

R6  Propensity score balance diagnostics.

Outputs -> tables_revision/*.csv

Run:  python chamberlain_revision_tables.py [--reps 300]
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import chamberlain_core as core
import chamberlain_comparators as cmp

SEED = 42
N_OBS = 3000
# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "tables_revision")
os.makedirs(OUT, exist_ok=True)

S_MAP = {"S1": "Female", "S2": "Minority", "S3": "Disabled"}


# ---------------------------------------------------------------------------
def table_r1_confounded() -> pd.DataFrame:
    """Every method applied to a provably unbiased, strongly confounded system."""
    df = core.simulate_data(n=N_OBS, scenario=6, seed=SEED)
    res = cmp.compare_all(df, "Scenario 6")

    par = res["parity"].set_index("Group")
    psm = res["psm"].set_index("group")
    _, pi0 = core.fit_baseline(df)
    gm = core.group_metrics(df, pi0).set_index("Subgroup")

    rows = []
    for s, lab in S_MAP.items():
        ch = gm.loc[f"{lab} ({s})"]
        rows.append({
            "Protected group": lab,
            "True structural effect": 0.0,
            "Statistical parity diff": par.loc[lab, "Statistical parity diff"],
            "Disparate impact ratio": par.loc[lab, "Disparate impact ratio"],
            "Passes four-fifths rule": par.loc[lab, "Passes 4/5 rule"],
            "PSM ATT": psm.loc[lab, "att"],
            "PSM p": psm.loc[lab, "p_value"],
            "Expected-outcome Δ": round(float(ch["G_U"]) / float(ch["n"]), 4),
            "Expected-outcome G*": ch["G_star"],
            "Expected-outcome FDR p": ch["p_fdr"],
        })
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/R1_confounded_comparison.csv", index=False)

    lrt = cmp.likelihood_ratio_test(df)
    pd.DataFrame([lrt]).to_csv(f"{OUT}/R1_confounded_lrt.csv", index=False)
    return out


def table_r2_false_positives(reps: int = 300) -> pd.DataFrame:
    """How often does each method flag disparity where none exists?"""
    counts = {k: 0 for k in
              ["Four-fifths rule", "Statistical parity |diff|>0.05",
               "PSM p<0.05", "Expected-outcome G* FDR p<0.05", "LRT p<0.05"]}
    est = {"parity": [], "psm": [], "chamberlain": []}

    for rep in range(reps):
        d = core.simulate_data(n=N_OBS, scenario=6, seed=20000 + rep)
        par = cmp.parity_metrics(d).set_index("Group").loc["Minority"]
        if not bool(par["Passes 4/5 rule"]):
            counts["Four-fifths rule"] += 1
        if abs(par["Statistical parity diff"]) > 0.05:
            counts["Statistical parity |diff|>0.05"] += 1
        est["parity"].append(par["Statistical parity diff"])

        _, pi0 = core.fit_baseline(d)
        gm = core.group_metrics(d, pi0).set_index("Subgroup").loc["Minority (S2)"]
        if gm["p_fdr"] < 0.05:
            counts["Expected-outcome G* FDR p<0.05"] += 1
        est["chamberlain"].append(float(gm["G_U"]) / float(gm["n"]))

        ps = cmp.propensity_score_match(d, "S2")
        if np.isfinite(ps["p_value"]) and ps["p_value"] < 0.05:
            counts["PSM p<0.05"] += 1
        est["psm"].append(ps["att"])

        if cmp.likelihood_ratio_test(d)["p_value"] < 0.05:
            counts["LRT p<0.05"] += 1

    key = {"Four-fifths rule": "parity",
           "Statistical parity |diff|>0.05": "parity",
           "PSM p<0.05": "psm",
           "Expected-outcome G* FDR p<0.05": "chamberlain",
           "LRT p<0.05": None}
    rows = []
    for k, v in counts.items():
        e = est.get(key[k]) if key[k] else None
        rows.append({
            "Method": k,
            "Flags disparity (%)": round(100 * v / reps, 1),
            "Nominal rate (%)": 5.0 if "p<0.05" in k else np.nan,
            "Mean estimated gap": round(float(np.mean(e)), 4) if e else np.nan,
            "True gap": 0.0,
            "Datasets": reps,
        })
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/R2_false_positive_rates.csv", index=False)
    return out


def table_r3_head_to_head() -> pd.DataFrame:
    """Method comparison where there genuinely is bias to detect."""
    frames = []
    for sc in (2, 3, 5):
        df = core.simulate_data(n=N_OBS, scenario=sc, seed=SEED)
        h = cmp.compare_all(df, f"Sc{sc}")["head_to_head"]
        h.insert(0, "Scenario", core.SCENARIO_LABELS[sc])
        frames.append(h)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(f"{OUT}/R3_head_to_head.csv", index=False)
    return out


def table_r4_lrt() -> pd.DataFrame:
    """Global fairness test across every scenario."""
    rows = []
    for sc in (1, 2, 3, 4, 5, 6):
        df = core.simulate_data(n=N_OBS, scenario=sc, seed=SEED)
        l = cmp.likelihood_ratio_test(df)
        rows.append({
            "Scenario": core.SCENARIO_LABELS[sc],
            "True bias present": sc in (2, 3, 5),
            "LR statistic": l["LR_statistic"],
            "df": l["df"],
            "p-value": f"{l['p_value']:.3g}",
            "Reject H0 at 5%": l["p_value"] < 0.05,
            "ΔBIC (null − full)": l["delta_BIC"],
            "log10 BF (Schwarz)": l["log10_BF_BIC_approx"],
        })
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/R4_likelihood_ratio.csv", index=False)
    return out


def table_r5_shapley() -> pd.DataFrame:
    """Shapley attribution against the IAS, and why they differ."""
    rows, feat = [], []
    for sc in (2, 3, 6):
        df = core.simulate_data(n=N_OBS, scenario=sc, seed=SEED)
        fit, d2 = core.fit_structural(df)
        params = np.asarray(fit.params)
        sh = cmp.shapley_attribution_share(df, params)

        design = d2[core.STRUCTURAL_COLS].values.astype(float)
        phi = cmp.shapley_linear(design, params[1:])
        ident = [i for i, n in enumerate(core.STRUCTURAL_COLS)
                 if not n.startswith("X")]
        merit = [i for i, n in enumerate(core.STRUCTURAL_COLS)
                 if n.startswith("X")]
        rows.append({
            "Scenario": core.SCENARIO_LABELS[sc],
            "Shapley identity share": sh["shapley_identity_share"],
            "IAS": sh["ias"],
            "Difference": sh["difference"],
            "Σ Var(φ) identity": round(float(phi[:, ident].var(axis=0, ddof=1).sum()), 4),
            "Var(Σ φ) identity": round(float(phi[:, ident].sum(axis=1).var(ddof=1)), 4),
            "Within-block cov (identity)": round(
                float(phi[:, ident].sum(axis=1).var(ddof=1)
                      - phi[:, ident].var(axis=0, ddof=1).sum()), 4),
            "Within-block cov (merit)": round(
                float(phi[:, merit].sum(axis=1).var(ddof=1)
                      - phi[:, merit].var(axis=0, ddof=1).sum()), 4),
        })
        f = sh["per_feature"]
        f.insert(0, "Scenario", core.SCENARIO_LABELS[sc])
        feat.append(f)

    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/R5_shapley_vs_ias.csv", index=False)
    pd.concat(feat, ignore_index=True).to_csv(
        f"{OUT}/R5_shapley_per_feature.csv", index=False)
    return out


def table_r6_balance() -> pd.DataFrame:
    """Covariate balance before and after matching."""
    frames = []
    for sc in (3, 6):
        df = core.simulate_data(n=N_OBS, scenario=sc, seed=SEED)
        for s, lab in S_MAP.items():
            r = cmp.propensity_score_match(df, s, seed=SEED)
            b = r["balance"]
            b.insert(0, "Group", lab)
            b.insert(0, "Scenario", core.SCENARIO_LABELS[sc])
            b["Matched %"] = r["matched_rate_pct"]
            frames.append(b)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(f"{OUT}/R6_psm_balance.csv", index=False)
    return out


# ---------------------------------------------------------------------------
def main(reps: int) -> None:
    t0 = time.time()
    pd.set_option("display.width", 200)

    print("R1 — confounded but unbiased system (Scenario 6)")
    print(table_r1_confounded().to_string(index=False), "\n")

    print("R4 — global fairness test across scenarios")
    print(table_r4_lrt().to_string(index=False), "\n")

    print("R3 — head to head where bias is present")
    print(table_r3_head_to_head().to_string(index=False), "\n")

    print("R5 — Shapley attribution vs the IAS")
    print(table_r5_shapley().to_string(index=False), "\n")

    print("R6 — propensity score balance")
    print(table_r6_balance().head(8).to_string(index=False), "\n")

    print(f"R2 — false-positive rates over {reps} bias-free datasets "
          "(slowest step)")
    print(table_r2_false_positives(reps).to_string(index=False), "\n")

    print(f"done in {time.time() - t0:.0f}s -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--skip-reps", action="store_true",
                    help="skip the replication table (the slow one)")
    a = ap.parse_args()
    if a.skip_reps:
        pd.set_option("display.width", 200)
        for f in (table_r1_confounded, table_r4_lrt, table_r3_head_to_head,
                  table_r5_shapley, table_r6_balance):
            print(f.__name__)
            print(f().to_string(index=False), "\n")
    else:
        main(a.reps)
