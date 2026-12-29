"""
chamberlain_hmda_cluster_sensitivity.py
=======================================

Second-revision sensitivity analysis (manuscript Section 8.8; Supporting
Information S2.3, Table S4).

The exact Poisson-binomial standard deviation used for the standardised gap
G* treats approval decisions as independent given the legitimate predictors.
Mortgage outcomes are unlikely to be: applicants in the same county share a
local economy, and applicants at the same lender share its underwriting.
This script recomputes the HMDA gaps with

  * cluster-robust standard deviations, clustering by county and by lender
    (Var(O_u - E_u) estimated as the sum over clusters of the squared
    within-cluster sum of residuals Z_i - pi_i), and
  * a county-level cluster bootstrap that refits the baseline on each of
    300 resamples of counties.

Input : the filtered Georgia 2025 extract written by
        chamberlain_fairness_hmda.py --lar ... --save-extract data/hmda_ga_2025_filtered.psv
Output: tables_hmda/table12_cluster_sensitivity.csv

Usage : python chamberlain_hmda_cluster_sensitivity.py [path/to/hmda_ga_2025_filtered.psv]
Requires only numpy and pandas.
"""
import os
import sys

import numpy as np
import pandas as pd

SEED, N_BOOT = 42, 300
DTI_MAP = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}
_HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    raw = pd.read_csv(path, sep="|", dtype=str)
    d = raw[raw.race1.isin(["3", "5"]) & raw.sex.isin(["1", "2"]) & raw.age62.isin(["Yes", "No"])].copy()
    num = lambda s: pd.to_numeric(s, errors="coerce")
    d["inc"], d["amt"] = num(d.income), num(d.loan_amount)
    d["dti_n"] = d.dti.map(DTI_MAP).fillna(num(d.dti))
    d["cltv_n"] = num(d.cltv)
    d = d[(d.inc > 0) & (d.amt > 0) & d.dti_n.notna() & d.cltv_n.between(1, 200)].reset_index(drop=True)
    return d


def logit(X, y, iters=50):
    """Logistic regression by Newton-Raphson (the expected-outcome baseline)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ ((p * (1 - p))[:, None] * X), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_HERE, "data", "hmda_ga_2025_filtered.psv")
    d = load(path)
    Z = d.action_taken.isin(["1", "2"]).astype(int).values
    S = {"Female": (d.sex == "2").values, "Black": (d.race1 == "3").values, "Age 62+": (d.age62 == "Yes").values}
    S["Female ∩ Black"] = S["Female"] & S["Black"]
    S["Black ∩ Age 62+"] = S["Black"] & S["Age 62+"]
    S["Female ∩ Black ∩ Age 62+"] = S["Female ∩ Black"] & S["Age 62+"]
    X = np.column_stack([np.log(d.inc), np.log(d.amt), d.dti_n.astype(float), d.cltv_n.astype(float)])
    X = np.column_stack([np.ones(len(X)), (X - X.mean(0)) / X.std(0, ddof=1)])
    county, lender = d.county.fillna("NA").values, d.lei.fillna("NA").values
    print(f"n = {len(d):,}; counties = {len(set(county))}; lenders = {len(set(lender))}")

    p = 1.0 / (1.0 + np.exp(-X @ logit(X, Z)))
    r = Z - p

    def clustered_sd(mask, cl):
        s = pd.Series(r[mask]).groupby(cl[mask]).sum()
        return float(np.sqrt((s ** 2).sum()))

    rows = []
    for g, m in S.items():
        G = r[m].sum()
        rows.append({"group": g, "n": int(m.sum()), "G": G,
                     "Gstar_indep": G / np.sqrt((p[m] * (1 - p[m])).sum()),
                     "Gstar_county": G / clustered_sd(m, county),
                     "Gstar_lender": G / clustered_sd(m, lender)})

    rng = np.random.default_rng(SEED)
    counties = np.unique(county)
    rows_of = {c: np.where(county == c)[0] for c in counties}
    boot = {g: [] for g in S}
    for _ in range(N_BOOT):
        ii = np.concatenate([rows_of[c] for c in rng.choice(counties, len(counties), replace=True)])
        pp = 1.0 / (1.0 + np.exp(-X[ii] @ logit(X[ii], Z[ii])))
        rr = Z[ii] - pp
        for g, m in S.items():
            boot[g].append(rr[m[ii]].sum())
    for row in rows:
        row["Gstar_county_boot"] = row["G"] / np.std(boot[row["group"]], ddof=1)
        row["SE_inflation_county"] = row["Gstar_indep"] / row["Gstar_county"]

    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    os.makedirs(os.path.join(_HERE, "tables_hmda"), exist_ok=True)
    out.to_csv(os.path.join(_HERE, "tables_hmda", "table12_cluster_sensitivity.csv"), index=False)


if __name__ == "__main__":
    main()
