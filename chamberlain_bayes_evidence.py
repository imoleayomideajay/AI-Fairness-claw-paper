"""
chamberlain_bayes_evidence.py
=============================

Answers two questions a reviewer is entitled to ask about the Bayesian layer:

  (a) Is it necessary, or is it decoration on top of the frequentist analysis?
  (b) If it is kept, how much do the conclusions depend on the priors?

(a) is answered by the Bayes factor. A likelihood ratio test can reject the
fairness null but can never support it: a non-significant LRT is an absence of
evidence, not evidence of absence. For an audit whose conclusion may be "this
system is fair" — which is the conclusion a deploying organisation most wants
to claim — that asymmetry is disqualifying. The Bayes factor quantifies
evidence in both directions on one scale, which is what makes the audit
decision-theoretic rather than merely inferential.

(b) is answered by refitting across a grid of prior scales and reporting how
far the posterior and the Bayes factor move. Posterior means are essentially
prior-independent at these sample sizes; the Bayes factor is not, because it
depends on the prior through the Lindley-Jeffreys mechanism, and the honest
thing is to show the grid rather than a single number.

Outputs -> tables_evidence/*.csv

Run in chunks:
    python chamberlain_bayes_evidence.py --scenario 3
    python chamberlain_bayes_evidence.py --scenario 6
    python chamberlain_bayes_evidence.py --summarise
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

import chamberlain_core as core
import chamberlain_comparators as cmp

SEED = 42
N_OBS = 3000
# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "tables_evidence")
RAW = os.path.join(OUT, "_raw")
os.makedirs(RAW, exist_ok=True)

#: Prior scales (standard deviations) swept for the sensitivity analysis. The
#: default used throughout the paper is (gamma 1.0, delta 0.5).
PRIOR_GRID = [
    ("very tight", 0.25, 0.125),
    ("tight", 0.5, 0.25),
    ("default", 1.0, 0.5),
    ("wide", 2.0, 1.0),
    ("very wide", 4.0, 2.0),
]


def fit(df: pd.DataFrame, sd_gamma: float, sd_delta: float,
        draws: int = 1000, tune: int = 1000, seed: int = SEED):
    d = df.copy()
    d["S1S2"] = d["S1"] * d["S2"]
    d["S1S3"] = d["S1"] * d["S3"]
    d["S2S3"] = d["S2"] * d["S3"]
    X = d[["X1", "X2", "X3", "X4"]].values.astype(float)
    S = d[["S1", "S2", "S3"]].values.astype(float)
    I = d[["S1S2", "S1S3", "S2S3"]].values.astype(float)
    Z = d["Z"].values.astype(int)

    with pm.Model():
        alpha = pm.Normal("alpha", 0, 2.0)
        beta = pm.Normal("beta", 0, 1.0, shape=4)
        gamma = pm.Normal("gamma", 0, sd_gamma, shape=3)
        delta = pm.Normal("delta", 0, sd_delta, shape=3)
        eta = alpha + pt.dot(X, beta) + pt.dot(S, gamma) + pt.dot(I, delta)
        pm.Bernoulli("Z_obs", logit_p=eta, observed=Z)
        idata = pm.sample(draws=draws, tune=tune, chains=4, random_seed=seed,
                          target_accept=0.90, progressbar=False)
    post = idata.posterior
    return {
        "gamma": post["gamma"].values.reshape(-1, 3),
        "delta": post["delta"].values.reshape(-1, 3),
        "alpha": post["alpha"].values.reshape(-1),
        "beta": post["beta"].values.reshape(-1, 4),
    }


def run_scenario(scenario: int, only: int | None = None) -> None:
    """Run the prior grid for one scenario. `only` runs a single grid point so
    the sweep can be executed in chunks and cached."""
    df = core.simulate_data(n=N_OBS, scenario=scenario, seed=SEED)
    grid = PRIOR_GRID if only is None else [PRIOR_GRID[only]]
    rows = []
    for name, sg, sd in grid:
        t = time.time()
        post = fit(df, sg, sd)
        bf = cmp.bayes_factor_savage_dickey(post, {"gamma": sg, "delta": sd})
        g_mean = post["gamma"].mean(axis=0)
        g_sd = post["gamma"].std(axis=0, ddof=1)
        d_mean = post["delta"].mean(axis=0)
        rows.append({
            "Scenario": scenario,
            "Prior": name,
            "sd_gamma": sg,
            "sd_delta": sd,
            "gamma_Female": round(float(g_mean[0]), 4),
            "gamma_Minority": round(float(g_mean[1]), 4),
            "gamma_Disabled": round(float(g_mean[2]), 4),
            "delta_FxM": round(float(d_mean[0]), 4),
            "post_sd_Minority": round(float(g_sd[1]), 4),
            "log10_BF01": bf["log10_BF01"],
            "evidence": bf["evidence"],
            "P(gamma_Minority<0)": round(float((post["gamma"][:, 1] < 0).mean()), 4),
        })
        print(f"  sc{scenario} {name:11} sd=({sg},{sd})  "
              f"log10 BF01 = {bf['log10_BF01']:+8.2f}   {time.time()-t:4.0f}s")
    suffix = "" if only is None else f"_p{only}"
    pd.DataFrame(rows).to_csv(f"{RAW}/evidence_s{scenario}{suffix}.csv", index=False)
    if only is not None:
        parts = [f"{RAW}/evidence_s{scenario}_p{i}.csv" for i in range(len(PRIOR_GRID))]
        if all(os.path.exists(x) for x in parts):
            pd.concat([pd.read_csv(x) for x in parts], ignore_index=True) \
                .to_csv(f"{RAW}/evidence_s{scenario}.csv", index=False)
            for x in parts:
                os.remove(x)
            print(f"  scenario {scenario}: all prior points done, assembled")


def summarise() -> None:
    parts = [pd.read_csv(f"{RAW}/{f}") for f in sorted(os.listdir(RAW))
             if f.startswith("evidence_s")]
    if not parts:
        raise SystemExit("no cached scenario runs found")
    all_df = pd.concat(parts, ignore_index=True)
    all_df.to_csv(f"{OUT}/table_prior_sensitivity.csv", index=False)

    # How much does each quantity move across the whole prior grid?
    rows = []
    for sc, blk in all_df.groupby("Scenario"):
        for col in ["gamma_Female", "gamma_Minority", "gamma_Disabled",
                    "delta_FxM", "log10_BF01"]:
            v = blk[col].astype(float)
            rows.append({
                "Scenario": int(sc),
                "Quantity": col,
                "Min": round(float(v.min()), 3),
                "Max": round(float(v.max()), 3),
                "Range": round(float(v.max() - v.min()), 3),
                "Range / |default|": (
                    round(float((v.max() - v.min()) /
                                abs(blk[blk.Prior == "default"][col].iloc[0])), 3)
                    if abs(blk[blk.Prior == "default"][col].iloc[0]) > 1e-9 else np.nan),
            })
    pd.DataFrame(rows).to_csv(f"{OUT}/table_prior_movement.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", type=int, choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--prior", type=int, help="run only this prior grid index")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.summarise:
        summarise()
    elif a.scenario:
        run_scenario(a.scenario, only=a.prior)
    else:
        for s in (3, 6):
            run_scenario(s)
        summarise()
