"""
chamberlain_comparators.py
==========================

Benchmarks the expected-outcome baseline against the alternatives a reviewer would
reasonably ask about, all computed on the same data so the comparison is like
for like.

Implemented here
----------------
1.  **Standard parity metrics** — statistical (demographic) parity difference,
    disparate impact ratio (the four-fifths rule), and equalised-odds gaps.
    These are the metrics the applied audit literature actually reports, and
    the ones the expected-outcome baseline is meant to improve on.

2.  **Propensity score matching (PSM)** — an alternative, non-parametric way of
    constructing the "explained" component. Instead of modelling the outcome
    given legitimate predictors, model *group membership* given legitimate
    predictors, match individuals on that propensity, and read the disparity
    off the matched comparison. PSM is the natural competitor to the
    regression baseline and the two make different assumptions, so it is worth
    reporting both.

3.  **Model-agnostic Shapley attribution** — global Shapley value decomposition
    of the fitted decision function. For a model linear in the log-odds the
    Shapley value has a closed form, so this is exact rather than sampled:
    for individual i and feature j,

        phi_ij = beta_j (x_ij - E[x_j]),

    which is the standard linear-model Shapley solution (Lundberg & Lee 2017,
    §4.1; Strumbelj & Kononenko 2014). Aggregating the squared Shapley values
    of the identity features and dividing by the total gives a Shapley-based
    analogue of the IAS. Showing that the two agree — and saying exactly when
    they diverge — is how the IAS earns its place alongside the Shapley
    literature rather than competing with it.

4.  **Likelihood ratio test** of the joint fairness null H0: gamma = delta = 0,
    which is the decision-theoretic counterpart of the per-coefficient tests.

5.  **Savage-Dickey Bayes factor** for the same null, which quantifies evidence
    *for* fairness rather than only failure to reject it. This is the thing a
    frequentist test structurally cannot give you, and it is the strongest
    single argument for keeping the Bayesian layer.

Everything is written to work on any frame with the S1/S2/S3, X1..X4, Z schema
used across this project, so it runs unchanged on the simulation, the ACS
employment audit and the ACS income audit.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import chamberlain_core as core

__all__ = [
    "parity_metrics",
    "propensity_score_match",
    "shapley_linear",
    "shapley_attribution_share",
    "likelihood_ratio_test",
    "bayes_factor_savage_dickey",
    "compare_all",
]

X_DEFAULT = ("X1", "X2", "X3", "X4")
S_COLS = ("S1", "S2", "S3")
S_LABELS = {"S1": "Female", "S2": "Minority", "S3": "Disabled"}


# ---------------------------------------------------------------------------
# 1. Standard parity metrics
# ---------------------------------------------------------------------------
def parity_metrics(df: pd.DataFrame, y_col: str = "Z",
                   truth_col: str | None = None) -> pd.DataFrame:
    """Demographic parity, disparate impact and equalised-odds gaps.

    These condition on nothing. That is precisely the criticism the expected-outcome
    baseline is built around: a parity difference confounds genuine disparity
    with legitimate differences in the predictors, which is the mechanism
    behind the Simpson's-paradox reversals reported in the credit-lending
    literature.

    `truth_col` (a ground-truth qualification label) enables the equalised-odds
    columns; on observational data it is usually unavailable, and the columns
    are returned as NaN — itself a point worth making, since equalised odds is
    undefined for most real audits.
    """
    rows = []
    Z = df[y_col].values.astype(float)
    for s in S_COLS:
        m = df[s].astype(bool).values
        r_in, r_out = Z[m].mean(), Z[~m].mean()
        row = {
            "Group": S_LABELS[s],
            "n": int(m.sum()),
            "Rate (group)": round(float(r_in), 4),
            "Rate (rest)": round(float(r_out), 4),
            "Statistical parity diff": round(float(r_in - r_out), 4),
            "Disparate impact ratio": round(float(r_in / r_out), 4) if r_out else np.nan,
            "Passes 4/5 rule": bool(r_out and (r_in / r_out) >= 0.8),
        }
        if truth_col and truth_col in df:
            Y = df[truth_col].values.astype(bool)
            tpr_in = Z[m & Y].mean() if (m & Y).any() else np.nan
            tpr_out = Z[~m & Y].mean() if (~m & Y).any() else np.nan
            fpr_in = Z[m & ~Y].mean() if (m & ~Y).any() else np.nan
            fpr_out = Z[~m & ~Y].mean() if (~m & ~Y).any() else np.nan
            row["TPR gap"] = round(float(tpr_in - tpr_out), 4)
            row["FPR gap"] = round(float(fpr_in - fpr_out), 4)
        else:
            row["TPR gap"] = np.nan
            row["FPR gap"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Propensity score matching
# ---------------------------------------------------------------------------
def propensity_score_match(df: pd.DataFrame, group_col: str,
                           x_cols: Sequence[str] = X_DEFAULT,
                           y_col: str = "Z",
                           caliper: float = 0.2,
                           seed: int = 42) -> dict:
    """1:1 nearest-neighbour matching on the logit propensity, with a caliper.

    The estimand is the ATT: the difference in decision rates between members
    of `group_col` and matched non-members with the same legitimate-predictor
    profile. Matching is with replacement, and the caliper is `caliper`
    standard deviations of the linear propensity (Rosenbaum & Rubin 1985), so
    individuals with no comparable counterpart are dropped rather than matched
    badly.

    Returns the ATT with a bootstrap-free analytic SE, the number matched, and
    balance diagnostics before and after matching. The balance table is the
    honest part: if standardised mean differences are still large after
    matching, the matched estimate is not credible and the table says so.
    """
    X = df[list(x_cols)].values.astype(float)
    T = df[group_col].astype(int).values
    Z = df[y_col].values.astype(float)

    ps_fit = sm.Logit(T, sm.add_constant(X)).fit(disp=False, maxiter=200)
    e = np.clip(ps_fit.predict(sm.add_constant(X)), 1e-6, 1 - 1e-6)
    lp = np.log(e / (1 - e))                       # match on the linear propensity
    cal = caliper * lp.std(ddof=1)

    treated = np.where(T == 1)[0]
    control = np.where(T == 0)[0]
    if treated.size == 0 or control.size == 0:
        raise ValueError(f"{group_col} has no variation")

    order = np.argsort(lp[control])
    c_sorted = control[order]
    lp_c = lp[c_sorted]

    matched_t, matched_c = [], []
    for i in treated:
        j = np.searchsorted(lp_c, lp[i])
        cand = [k for k in (j - 1, j) if 0 <= k < len(lp_c)]
        if not cand:
            continue
        best = min(cand, key=lambda k: abs(lp_c[k] - lp[i]))
        if abs(lp_c[best] - lp[i]) <= cal:
            matched_t.append(i)
            matched_c.append(c_sorted[best])

    matched_t = np.array(matched_t, dtype=int)
    matched_c = np.array(matched_c, dtype=int)
    n_m = matched_t.size

    if n_m < 30:
        return {"group": S_LABELS.get(group_col, group_col), "n_matched": n_m,
                "att": np.nan, "se": np.nan, "p_value": np.nan,
                "matched_rate_pct": 0.0, "balance": pd.DataFrame()}

    diff = Z[matched_t] - Z[matched_c]
    att = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n_m))
    p = float(2 * stats.norm.sf(abs(att / se))) if se > 0 else np.nan

    def smd(idx_t, idx_c):
        out = []
        for k, col in enumerate(x_cols):
            a, b = X[idx_t, k], X[idx_c, k]
            pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            out.append(np.nan if pooled == 0 else (a.mean() - b.mean()) / pooled)
        return out

    balance = pd.DataFrame({
        "Predictor": list(x_cols),
        "SMD before": np.round(smd(treated, control), 4),
        "SMD after": np.round(smd(matched_t, matched_c), 4),
    })

    return {
        "group": S_LABELS.get(group_col, group_col),
        "n_matched": int(n_m),
        "matched_rate_pct": round(100 * n_m / treated.size, 1),
        "att": round(att, 4),
        "se": round(se, 4),
        "p_value": round(p, 6) if np.isfinite(p) else np.nan,
        "max_abs_smd_after": round(float(np.nanmax(np.abs(balance["SMD after"]))), 4),
        "balance": balance,
    }


# ---------------------------------------------------------------------------
# 3. Shapley attribution
# ---------------------------------------------------------------------------
def shapley_linear(design: np.ndarray, coefs: np.ndarray) -> np.ndarray:
    """Exact Shapley values for a model linear in the link scale.

    phi_ij = beta_j (x_ij - mean_j). For a linear function this is the unique
    solution satisfying efficiency, symmetry, dummy and additivity, so no
    sampling approximation is needed and the result is exact rather than
    estimated (Lundberg & Lee 2017).
    """
    centred = design - design.mean(axis=0, keepdims=True)
    return centred * coefs[np.newaxis, :]


def shapley_attribution_share(df: pd.DataFrame, params: np.ndarray) -> dict:
    """Shapley-based analogue of the IAS, and the comparison between them.

    The global importance of feature j is taken as Var(phi_j) over individuals,
    which is the variance-based aggregation used in the Shapley-Lorenz and
    global-Shapley literature. Summing over the identity features and dividing
    by the total gives a quantity directly comparable to the IAS.

    The two coincide exactly when the identity and merit blocks are
    uncorrelated, and differ by the cross-block covariance otherwise. Reporting
    both makes that dependence visible instead of burying it.
    """
    d = df.copy()
    d["S1S2"] = d["S1"] * d["S2"]
    d["S1S3"] = d["S1"] * d["S3"]
    d["S2S3"] = d["S2"] * d["S3"]
    design = d[core.STRUCTURAL_COLS].values.astype(float)
    coefs = np.asarray(params, dtype=float)[1:]        # drop the intercept

    phi = shapley_linear(design, coefs)
    var_j = phi.var(axis=0, ddof=1)
    names = core.STRUCTURAL_COLS
    merit_idx = [i for i, n in enumerate(names) if n.startswith("X")]
    ident_idx = [i for i, n in enumerate(names) if not n.startswith("X")]

    total = var_j.sum()
    share_ident = float(var_j[ident_idx].sum() / total) if total > 0 else 0.0

    per_feature = pd.DataFrame({
        "Feature": [core.STRUCTURAL_NAMES[1:][i] for i in range(len(names))],
        "Block": ["merit" if i in merit_idx else "identity" for i in range(len(names))],
        "Mean |Shapley|": np.round(np.abs(phi).mean(axis=0), 4),
        "Var(Shapley)": np.round(var_j, 4),
        "Share of total": np.round(var_j / total, 4) if total > 0 else 0.0,
    }).sort_values("Var(Shapley)", ascending=False)

    ias = core.compute_ias(d, params=params)
    return {
        "shapley_identity_share": round(share_ident, 4),
        "ias": round(ias["ias_freq"], 4),
        "difference": round(share_ident - ias["ias_freq"], 4),
        "cov_share_of_total": round(ias["freq_cov_share_of_total"], 4),
        "per_feature": per_feature,
    }


# ---------------------------------------------------------------------------
# 4. Likelihood ratio test of the joint fairness null
# ---------------------------------------------------------------------------
def likelihood_ratio_test(df: pd.DataFrame,
                          x_cols: Sequence[str] = X_DEFAULT,
                          y_col: str = "Z") -> dict:
    """LRT of H0: gamma = delta = 0 against the structural alternative.

    Under H0 the audited system satisfies the baseline for every group and
    every pairwise intersection simultaneously, so this is a single global
    test of "the system is fair" rather than a family of per-group tests. The
    statistic is 2(l_full - l_null) with six degrees of freedom (three main
    effects, three interactions).
    """
    y = df[y_col].values.astype(int)
    d = df.copy()
    d["S1S2"] = d["S1"] * d["S2"]
    d["S1S3"] = d["S1"] * d["S3"]
    d["S2S3"] = d["S2"] * d["S3"]

    null = sm.Logit(y, sm.add_constant(d[list(x_cols)].values.astype(float))
                    ).fit(disp=False, maxiter=300)
    full = sm.Logit(y, sm.add_constant(d[core.STRUCTURAL_COLS].values.astype(float))
                    ).fit(disp=False, maxiter=300)

    stat = float(2 * (full.llf - null.llf))
    dfree = int(full.df_model - null.df_model)
    p = float(stats.chi2.sf(stat, dfree))
    n = len(d)
    return {
        "loglik_null": round(float(null.llf), 2),
        "loglik_full": round(float(full.llf), 2),
        "LR_statistic": round(stat, 3),
        "df": dfree,
        "p_value": p,
        # Information criteria: a like-for-like model-selection view that does
        # not depend on a significance threshold.
        "AIC_null": round(float(null.aic), 1),
        "AIC_full": round(float(full.aic), 1),
        "BIC_null": round(float(null.bic), 1),
        "BIC_full": round(float(full.bic), 1),
        "delta_BIC": round(float(null.bic - full.bic), 1),
        # Schwarz approximation to the Bayes factor for the structural model.
        "log10_BF_BIC_approx": round(float((null.bic - full.bic) / (2 * np.log(10))), 2),
        "n": n,
    }


# ---------------------------------------------------------------------------
# 5. Savage-Dickey Bayes factor
# ---------------------------------------------------------------------------
def bayes_factor_savage_dickey(posterior: Mapping[str, np.ndarray],
                               prior_sd: Mapping[str, float]) -> dict:
    """BF for H0: gamma = delta = 0 via the Savage-Dickey density ratio.

    For a nested point null the Bayes factor equals the ratio of posterior to
    prior density evaluated at the null (Dickey 1971; Wagenmakers et al. 2010):

        BF_01 = p(theta = 0 | data) / p(theta = 0).

    The posterior density at zero is obtained from a multivariate normal
    approximation to the six-dimensional posterior of (gamma, delta). That
    approximation is good when the posterior is unimodal and roughly
    elliptical, which it is here at these sample sizes; for small samples a
    bridge-sampling estimate would be preferable and the limitation is stated
    in the manuscript.

    Reporting BF alongside the LRT answers a question the LRT cannot: a large
    BF_01 is positive evidence *for* fairness, whereas a non-significant LRT is
    only an absence of evidence against it. For an audit whose conclusion may
    be "this system is fair", that distinction is the whole point.
    """
    g = np.asarray(posterior["gamma"]).reshape(-1, 3)
    d = np.asarray(posterior["delta"]).reshape(-1, 3)
    theta = np.hstack([g, d])                        # (L, 6)

    mu = theta.mean(axis=0)
    cov = np.cov(theta, rowvar=False)
    cov += np.eye(6) * 1e-10                         # numerical floor
    post_at_0 = float(stats.multivariate_normal.logpdf(np.zeros(6), mu, cov))

    sds = np.array([prior_sd["gamma"]] * 3 + [prior_sd["delta"]] * 3)
    prior_at_0 = float(stats.multivariate_normal.logpdf(
        np.zeros(6), np.zeros(6), np.diag(sds ** 2)))

    log_bf01 = post_at_0 - prior_at_0
    log10_bf01 = log_bf01 / np.log(10)

    # Kass & Raftery (1995) grades, stated against the alternative when the
    # evidence points that way.
    a = abs(log10_bf01)
    grade = ("barely worth mentioning" if a < 0.5 else
             "substantial" if a < 1 else
             "strong" if a < 2 else "decisive")
    direction = "for fairness (H0)" if log10_bf01 > 0 else "against fairness (H1)"

    return {
        "log10_BF01": round(float(log10_bf01), 3),
        "BF01": float(np.exp(np.clip(log_bf01, -700, 700))),
        "log10_BF10": round(float(-log10_bf01), 3),
        "evidence": f"{grade} evidence {direction}",
    }


# ---------------------------------------------------------------------------
# Convenience: run the whole comparison on one dataset
# ---------------------------------------------------------------------------
def compare_all(df: pd.DataFrame, label: str,
                x_cols: Sequence[str] = X_DEFAULT,
                posterior: Mapping[str, np.ndarray] | None = None,
                prior_sd: Mapping[str, float] | None = None,
                truth_col: str | None = None,
                seed: int = 42) -> dict:
    """Expected-outcome baseline against every comparator, on one dataset."""
    out: dict = {"label": label, "n": len(df)}

    _, pi0 = core.fit_baseline(df, x_cols=x_cols)
    fit, d2 = core.fit_structural(df)
    params = np.asarray(fit.params, dtype=float)

    gm = core.group_metrics(df, pi0, x_cols=x_cols)
    out["chamberlain"] = gm

    out["parity"] = parity_metrics(df, truth_col=truth_col)

    psm_rows, balance = [], {}
    for s in S_COLS:
        r = propensity_score_match(df, s, x_cols=x_cols, seed=seed)
        balance[S_LABELS[s]] = r.pop("balance")
        psm_rows.append(r)
    out["psm"] = pd.DataFrame(psm_rows)
    out["psm_balance"] = balance

    out["shapley"] = shapley_attribution_share(df, params)
    out["lrt"] = likelihood_ratio_test(df, x_cols=x_cols)

    if posterior is not None and prior_sd is not None:
        out["bayes_factor"] = bayes_factor_savage_dickey(posterior, prior_sd)

    # Head-to-head on the probability scale: each method's estimate of the
    # disparity for each singleton protected group.
    rows = []
    for s in S_COLS:
        lab = S_LABELS[s]
        ch = gm.set_index("Subgroup").loc[f"{lab} (S{s[-1]})"]
        par = out["parity"].set_index("Group").loc[lab]
        ps = out["psm"].set_index("group").loc[lab]
        rows.append({
            "Group": lab,
            "Statistical parity": par["Statistical parity diff"],
            "Expected-outcome Δ": round(float(ch["G_U"]) / float(ch["n"]), 4),
            "PSM (ATT)": ps["att"],
            "PSM max |SMD|": ps["max_abs_smd_after"],
        })
    out["head_to_head"] = pd.DataFrame(rows)
    return out
