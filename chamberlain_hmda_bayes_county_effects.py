"""
chamberlain_hmda_bayes_county_effects.py
========================================

Second-revision Bayesian sensitivity analysis (manuscript Section 8.8;
Supporting Information S2.3, Table S3, final column).

Borrowers in the same county share unobserved local economic factors, so their
approval outcomes are correlated. Instead of only widening standard errors
(chamberlain_hmda_cluster_sensitivity.py), this script learns those factors with
a Bayesian hierarchical model: a normally distributed random effect for each
county, with standard deviation tau ~ HalfNormal(1), added to

  1. the expected-outcome baseline (legitimate predictors only), and
  2. the structural model (plus protected main effects and pairwise interactions).

Priors elsewhere are the revised defaults: alpha ~ N(0, 2^2); beta, gamma,
delta ~ N(0, 1). Sampling: NUTS, 4 chains x 1,000 draws after 1,500 tuning
iterations.

The gap against the hierarchical baseline is G = O - E, with E averaged over the
posterior; its standardised value divides by sqrt(mean binomial variance +
posterior variance of E).

Input : data/hmda_ga_2025_filtered.psv (from chamberlain_fairness_hmda.py --lar ... --save-extract)
Output: tables_hmda/table13_bayes_county_effects_gaps.csv
        tables_hmda/table14_bayes_county_effects_structural.csv
        tables_hmda/bayes_county_effects_summary.json
Usage : python chamberlain_hmda_bayes_county_effects.py [path/to/hmda_ga_2025_filtered.psv]
Requires: numpy, pandas, scipy, pymc, arviz.  Runtime: about 8 minutes on 2 cores.
"""
import json
import os
import sys

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy.stats import norm

from chamberlain_hmda_cluster_sensitivity import load

SEED = 42
_HERE = os.path.dirname(os.path.abspath(__file__))


def hdi(x, p=0.95):
    x = np.sort(np.asarray(x).ravel())
    k = int(np.floor(p * len(x)))
    i = int(np.argmin(x[k:] - x[:len(x) - k]))
    return [float(x[i]), float(x[i + k])]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "data", "hmda_ga_2025_filtered.psv")
    d = load(path)
    Z = d.action_taken.isin(["1", "2"]).astype(int).values
    S1 = (d.sex == "2").values.astype(float)
    S2 = (d.race1 == "3").values.astype(float)
    S3 = (d.age62 == "Yes").values.astype(float)
    X = np.column_stack([np.log(d.inc), np.log(d.amt), d.dti_n.astype(float), d.cltv_n.astype(float)])
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    _, cidx = np.unique(d.county.fillna("NA").values, return_inverse=True)
    C = int(cidx.max() + 1)
    groups = {"Female": S1 == 1, "Black": S2 == 1, "Age 62+": S3 == 1, "Female ∩ Black": (S1 * S2) == 1,
              "Black ∩ Age 62+": (S2 * S3) == 1, "Female ∩ Black ∩ Age 62+": (S1 * S2 * S3) == 1}

    def fit(structural):
        with pm.Model():
            a = pm.Normal("alpha", 0, 2)
            b = pm.Normal("beta", 0, 1, shape=4)
            tau = pm.HalfNormal("tau", 1)
            z = pm.Normal("z", 0, 1, shape=C)            # non-centred county effects
            eta = a + pm.math.dot(X, b) + tau * z[cidx]
            if structural:
                g = pm.Normal("gamma", 0, 1, shape=3)
                dl = pm.Normal("delta", 0, 1, shape=3)
                eta = eta + pm.math.dot(np.column_stack([S1, S2, S3]), g) \
                    + pm.math.dot(np.column_stack([S1 * S2, S1 * S3, S2 * S3]), dl)
            pm.Bernoulli("Z", logit_p=eta, observed=Z)
            return pm.sample(draws=1000, tune=1500, chains=4, cores=2, target_accept=0.9,
                             random_seed=SEED, progressbar=False)

    out = {}
    ib = fit(False)
    post = ib.posterior.to_dataset().stack(s=("chain", "draw"))
    A, B, T, Zc = post["alpha"].values, post["beta"].values, post["tau"].values, post["z"].values
    out["baseline_rhat_max"] = float(az.summary(ib)["r_hat"].max())
    acc = {g: {"E": [], "V": []} for g in groups}
    for s0 in range(0, A.shape[0], 200):
        sl = slice(s0, s0 + 200)
        p = 1 / (1 + np.exp(-(A[sl][None, :] + X @ B[:, sl] + T[sl][None, :] * Zc[cidx][:, sl])))
        for g, m in groups.items():
            acc[g]["E"] += list(p[m].sum(0))
            acc[g]["V"] += list((p[m] * (1 - p[m])).sum(0))
    rows = []
    for g, m in groups.items():
        E, V = np.array(acc[g]["E"]), np.array(acc[g]["V"])
        G = Z[m].sum() - E.mean()
        rows.append({"group": g, "n": int(m.sum()), "O": int(Z[m].sum()), "E_countyRE": E.mean(),
                     "G_countyRE": G, "Gstar_countyRE_in_baseline": G / np.sqrt(V.mean() + E.var())})
    gaps = pd.DataFrame(rows)
    print(gaps.round(3).to_string(index=False))
    out["tau_mean"], out["tau_hdi"] = float(T.mean()), hdi(T)
    out["icc_latent_mean"] = float((T ** 2 / (T ** 2 + np.pi ** 2 / 3)).mean())

    isx = fit(True)
    summ = az.summary(isx, var_names=["gamma", "delta", "tau"])
    print(summ)
    out["structural_rhat_max"] = float(az.summary(isx)["r_hat"].max())
    ps = isx.posterior.to_dataset()
    gB, dBA = ps["gamma"].values[..., 1].ravel(), ps["delta"].values[..., 2].ravel()
    out.update({"gamma_black_mean": float(gB.mean()), "gamma_black_hdi": hdi(gB), "OR_black": float(np.exp(gB.mean())),
                "P_gamma_black_lt0": float((gB < 0).mean()),
                "log10BF01_black_normalapprox": float(np.log10(norm.pdf(0, gB.mean(), gB.std()) / norm.pdf(0, 0, 1))),
                "delta_black_age_mean": float(dBA.mean()), "delta_black_age_hdi": hdi(dBA),
                "P_delta_black_age_lt0": float((dBA < 0).mean())})
    print(json.dumps(out, indent=1))
    tdir = os.path.join(_HERE, "tables_hmda")
    os.makedirs(tdir, exist_ok=True)
    gaps.to_csv(os.path.join(tdir, "table13_bayes_county_effects_gaps.csv"), index=False)
    summ.to_csv(os.path.join(tdir, "table14_bayes_county_effects_structural.csv"))
    json.dump(out, open(os.path.join(tdir, "bayes_county_effects_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
