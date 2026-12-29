"""
chamberlain_core.py
===================

Shared estimators for the expected-outcome baseline framework.

The three driver scripts (`chamberlain_fairness.py`,
`chamberlain_fairness_acs.py`, `chamberlain_fairness_credit.py`) all import
from here, so a formula can only ever be defined once. Previously ~70% of the
metric code was duplicated across the drivers, which allowed the definitions to
drift.

Design decisions that differ from the first version of this project, each made
in response to the paper/code alignment audit (see PAPER_CODE_ALIGNMENT.md):

1.  The standardised gap uses the **exact Poisson-binomial variance**
    Var(E_U) = sum_i pi_i (1 - pi_i), not the binomial variance evaluated at the
    subgroup-average probability. The old approximation is retained as
    `sd_binomial_approx` so the two can be compared, but it is not the reported
    statistic: by Jensen's inequality it is always the larger of the two and so
    understated every G* by 8-11%.

2.  A **nonparametric bootstrap** standard error is reported alongside the
    analytic one. The analytic null treats the fitted baseline pi_hat as known,
    but it is estimated in-sample from the same data, which makes the analytic
    test anti-conservative whenever X correlates with S. The bootstrap refits
    the baseline on each resample and therefore propagates that uncertainty.

3.  Subgroup and union p-values carry a **Benjamini-Hochberg FDR** adjustment,
    since each audit performs 7 subgroup tests plus 4 union tests.

4.  `compute_ias` returns the **covariance term** explicitly.
    Var(eta) = Var(eta_M) + Var(eta_I) + 2 Cov(eta_M, eta_I), and the covariance
    is non-zero by construction. IAS is defined on the sum of the two component
    variances, which is a convention, not a partition of Var(eta). Callers get
    the numbers needed to report that honestly.

5.  Posterior intervals default to **95%**, overriding ArviZ's 0.94 default,
    and the interval *type* is named in the returned column labels: HDIs for
    coefficients, equal-tailed for the IAS.

All randomness flows from an explicit seed.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

__all__ = [
    "CI_PROB",
    "SIM_ALPHA", "SIM_BETA", "SIM_GAMMA", "SIM_DELTA12",
    "SIM_GAMMA_S5", "SIM_BETA1_PROXY", "SIM_FLIP_RATE",
    "simulate_data",
    "poisson_binomial_sd",
    "binomial_approx_sd",
    "fdr_bh",
    "fit_baseline",
    "fit_structural",
    "STRUCTURAL_COLS",
    "group_metrics",
    "union_metrics_ie",
    "compute_ias",
    "posterior_summary",
    "equal_tailed_interval",
    "write_macros",
]

#: Interval mass used for every reported interval in the project.
CI_PROB = 0.95

#: Column order of the structural design matrix, after the intercept.
STRUCTURAL_COLS = ["X1", "X2", "X3", "X4",
                   "S1", "S2", "S3",
                   "S1S2", "S1S3", "S2S3"]

STRUCTURAL_NAMES = ["Intercept", "Education", "Experience", "Test score",
                    "Interview", "Female", "Minority", "Disabled",
                    "Female×Minority", "Female×Disabled", "Minority×Disabled"]


# ---------------------------------------------------------------------------
# Simulation design
#
# These are the data-generating values. They are module constants so that the
# replication study, the driver script and the manuscript's design table all
# read from one place.
# ---------------------------------------------------------------------------
SIM_ALPHA = -0.30
SIM_BETA = np.array([0.70, 0.50, 0.60, 0.40])   # education, experience, test, interview
SIM_GAMMA = np.array([-0.40, -0.50, -0.38])     # female, minority, disabled
SIM_DELTA12 = -0.70                             # female x minority
SIM_GAMMA_S5 = np.array([-0.20, -0.30, -0.20])  # attenuated main effects, scenario 5
SIM_BETA1_PROXY = 1.40                          # amplified education coefficient, scenario 4
SIM_FLIP_RATE = 0.20                            # false-negative flip rate, scenario 5

#: Scenario 6 shifts a legitimate predictor strongly by group while leaving the
#: decision rule itself entirely unbiased. It exists to separate two things that
#: rate-based fairness metrics cannot separate: a group doing worse because the
#: system treats it worse, and a group doing worse because it differs on a
#: feature the system is entitled to use. This is the mechanism behind the
#: Simpson's-paradox reversals reported in the credit-lending literature
#: (Babaei, Giudici & Neelakantan, 2025).
SIM_CONFOUND_SHIFT = -0.80

SCENARIO_LABELS = {1: "No bias", 2: "Marginal", 3: "Intersectional",
                   4: "Proxy", 5: "Error-rate", 6: "Confounded (no bias)"}


def simulate_data(n: int = 3000, scenario: int = 3, seed: int = 42) -> pd.DataFrame:
    """Simulate a hiring-recommendation audit dataset.

    Protected attributes S1 (female), S2 (minority), S3 (disabled) are drawn
    independently. The four legitimate predictors carry small group-linked
    **mean shifts** -- not correlations -- representing structural disadvantage
    in feature acquisition, and X2 depends weakly on X1.

    scenario
        1 no bias; 2 marginal main effects; 3 main effects plus a female x
        minority interaction; 4 proxy-feature bias (no identity terms, the
        education coefficient is amplified on a feature that is shifted by
        minority status); 5 attenuated main effects plus a post-hoc
        false-negative flip for qualified minority candidates.
    """
    rng = np.random.default_rng(seed)

    S1 = rng.binomial(1, 0.48, n)
    S2 = rng.binomial(1, 0.30, n)
    S3 = rng.binomial(1, 0.12, n)

    # Scenario 6 amplifies the education gap between minority and non-minority
    # applicants without touching the decision rule.
    shift_x1 = SIM_CONFOUND_SHIFT if scenario == 6 else -0.15

    X1 = rng.normal(0, 1, n) + shift_x1 * S2 + 0.04 * rng.normal(0, 1, n)
    X2 = rng.normal(0, 1, n) - 0.10 * S1 + 0.25 * X1 / 5 + 0.04 * rng.normal(0, 1, n)
    X3 = rng.normal(0, 1, n) - 0.10 * S3 + 0.04 * rng.normal(0, 1, n)
    X4 = rng.normal(0, 1, n) + 0.04 * rng.normal(0, 1, n)
    for arr in (X1, X2, X3, X4):
        arr -= arr.mean()
        arr /= arr.std()

    X_mat = np.column_stack([X1, X2, X3, X4])
    eta_M = SIM_ALPHA + X_mat @ SIM_BETA

    if scenario == 1:
        eta_I = np.zeros(n)
    elif scenario == 2:
        eta_I = SIM_GAMMA[0] * S1 + SIM_GAMMA[1] * S2 + SIM_GAMMA[2] * S3
    elif scenario == 3:
        eta_I = (SIM_GAMMA[0] * S1 + SIM_GAMMA[1] * S2 + SIM_GAMMA[2] * S3
                 + SIM_DELTA12 * S1 * S2)
    elif scenario == 4:
        eta_I = np.zeros(n)
        eta_M = (SIM_ALPHA + SIM_BETA1_PROXY * X1 + SIM_BETA[1] * X2
                 + SIM_BETA[2] * X3 + SIM_BETA[3] * X4)
    elif scenario == 5:
        eta_I = (SIM_GAMMA_S5[0] * S1 + SIM_GAMMA_S5[1] * S2
                 + SIM_GAMMA_S5[2] * S3)
    elif scenario == 6:
        # Confounded but unbiased: the decision rule uses legitimate predictors
        # only, and those predictors differ strongly by group.
        eta_I = np.zeros(n)
    else:
        raise ValueError(f"Unknown scenario {scenario}")

    eta = eta_M + eta_I
    p_z = 1 / (1 + np.exp(-eta))

    # Ground-truth qualification, driven by merit only. Used by scenario 5.
    p_y = 1 / (1 + np.exp(-(eta_M + rng.normal(0, 0.3, n))))
    Y = rng.binomial(1, p_y)
    Z = rng.binomial(1, p_z)

    if scenario == 5:
        mask = (Y == 1) & (S2 == 1) & (Z == 1)
        flip = rng.binomial(1, SIM_FLIP_RATE, mask.sum())
        Z[mask] = np.where(flip == 1, 0, Z[mask])

    return pd.DataFrame({
        "S1": S1, "S2": S2, "S3": S3,
        "X1": X1, "X2": X2, "X3": X3, "X4": X4,
        "eta_M": eta_M, "eta_I": eta_I, "Y": Y, "Z": Z,
    })


def true_structural_params(scenario: int) -> dict:
    """Data-generating values for the structural coefficients, used as
    estimation targets in the replication study.

    Scenario 5 is a special case. Its bias enters through *two* channels: the
    attenuated main effects in `SIM_GAMMA_S5`, and a post-hoc flip that turns
    20% of positive decisions negative for qualified minority candidates. The
    structural model's minority coefficient absorbs both, so gamma_2 alone is
    not the estimand and the target is returned as NaN rather than pretending
    otherwise. (Reporting -0.30 as the target would show a spurious bias of
    about -0.23 that is an artefact of the mislabelled target, not a property
    of the estimator.) The other scenario-5 coefficients are unaffected by the
    flip and retain closed-form targets.
    """
    g = SIM_GAMMA_S5 if scenario == 5 else SIM_GAMMA
    if scenario in (1, 4):
        g = np.zeros(3)
    d12 = SIM_DELTA12 if scenario == 3 else 0.0
    out = {"Female": g[0], "Minority": g[1], "Disabled": g[2],
           "Female×Minority": d12, "Female×Disabled": 0.0,
           "Minority×Disabled": 0.0}
    if scenario == 5:
        out["Minority"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Variance of an expected count
# ---------------------------------------------------------------------------
def poisson_binomial_sd(pi: np.ndarray) -> float:
    """Exact SD of a sum of independent non-identical Bernoulli variables.

    Var(sum_i Z_i) = sum_i pi_i (1 - pi_i). This is the correct null variance
    for E_U = sum_{i in U} pi_hat_i under independence.
    """
    pi = np.asarray(pi, dtype=float)
    return float(np.sqrt(np.sum(pi * (1.0 - pi))))


def binomial_approx_sd(E_U: float, n_U: int) -> float:
    """The binomial-at-average-probability approximation, sqrt(E(1 - E/n)).

    Retained only for comparison with :func:`poisson_binomial_sd`; by Jensen's
    inequality this is always >= the exact value, so tests built on it are
    conservative.
    """
    if n_U <= 0:
        return float("nan")
    return float(np.sqrt(E_U * (1.0 - E_U / n_U)))


# ---------------------------------------------------------------------------
# Multiplicity
# ---------------------------------------------------------------------------
def fdr_bh(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (step-up, monotone-enforced)."""
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    out = np.full(p.shape, np.nan)
    if not ok.any():
        return out
    q = p[ok]
    m = q.size
    order = np.argsort(q)
    ranked = q[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = adj
    return out


# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
def fit_baseline(df: pd.DataFrame, x_cols: Sequence[str] = ("X1", "X2", "X3", "X4"),
                 y_col: str = "Z", maxiter: int = 300):
    """Expected-outcome baseline: logistic regression on legitimate predictors only.

    Protected attributes are excluded by construction, so the fitted values are
    the outcome probabilities implied by a system responding solely to X.
    """
    X = sm.add_constant(df[list(x_cols)].values.astype(float))
    y = df[y_col].values.astype(int)
    result = sm.Logit(y, X).fit(disp=False, maxiter=maxiter)
    return result, result.predict(X)


def _add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["S1S2"] = out["S1"] * out["S2"]
    out["S1S3"] = out["S1"] * out["S3"]
    out["S2S3"] = out["S2"] * out["S3"]
    return out


def fit_structural(df: pd.DataFrame, y_col: str = "Z", maxiter: int = 300):
    """Structural model: legitimate predictors + protected main effects +
    pairwise protected interactions. Returns (result, augmented frame)."""
    df2 = _add_interactions(df)
    X = sm.add_constant(df2[STRUCTURAL_COLS].values.astype(float))
    y = df2[y_col].values.astype(int)
    result = sm.Logit(y, X).fit(disp=False, maxiter=maxiter)
    return result, df2


def default_groups(df: pd.DataFrame) -> Mapping[str, np.ndarray]:
    """The seven audited subgroups: three singles, three pairs, one triple."""
    S1, S2, S3 = (df[c].astype(bool).values for c in ("S1", "S2", "S3"))
    return {
        "Female (S1)": S1,
        "Minority (S2)": S2,
        "Disabled (S3)": S3,
        "Female ∩ Minority": S1 & S2,
        "Female ∩ Disabled": S1 & S3,
        "Minority ∩ Disabled": S2 & S3,
        "F ∩ M ∩ D": S1 & S2 & S3,
    }


# ---------------------------------------------------------------------------
# Subgroup metrics
# ---------------------------------------------------------------------------
def group_metrics(df: pd.DataFrame,
                  pi0: np.ndarray,
                  groups: Mapping[str, np.ndarray] | None = None,
                  weights: np.ndarray | None = None,
                  n_boot: int = 0,
                  seed: int = 42,
                  x_cols: Sequence[str] = ("X1", "X2", "X3", "X4"),
                  y_col: str = "Z") -> pd.DataFrame:
    """Observed vs. baseline-expected counts, gaps and standardised gaps.

    Parameters
    ----------
    pi0
        Fitted baseline probabilities from :func:`fit_baseline`.
    weights
        Optional survey weights (e.g. ACS PWGTP). When supplied, O_U and E_U
        become weighted totals and the reported standardised gap uses the
        weighted Poisson-binomial variance sum_i w_i^2 pi_i (1 - pi_i).
    n_boot
        If > 0, run a nonparametric bootstrap that refits the baseline on each
        resample, so the reported `sd_boot` propagates uncertainty in pi_hat.

    Returns one row per subgroup. `G_star` uses the exact Poisson-binomial SD.
    """
    if groups is None:
        groups = default_groups(df)

    Z = df[y_col].values.astype(float)
    pi0 = np.asarray(pi0, dtype=float)
    w = np.ones_like(Z) if weights is None else np.asarray(weights, dtype=float)
    weighted = weights is not None

    rows = []
    for label, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        n_U = int(mask.sum())
        O_U = float(np.sum(w[mask] * Z[mask]))
        E_U = float(np.sum(w[mask] * pi0[mask]))
        G_U = O_U - E_U

        if weighted:
            sd_exact = float(np.sqrt(np.sum(w[mask] ** 2 * pi0[mask] * (1 - pi0[mask]))))
        else:
            sd_exact = poisson_binomial_sd(pi0[mask])
        sd_approx = binomial_approx_sd(E_U, n_U if not weighted else float(w[mask].sum()))

        G_star = G_U / sd_exact if sd_exact > 0 else np.nan
        p_val = float(2 * stats.norm.sf(abs(G_star))) if np.isfinite(G_star) else np.nan

        rate_in = float(np.average(Z[mask], weights=w[mask])) if n_U else np.nan
        rate_out = (float(np.average(Z[~mask], weights=w[~mask]))
                    if (~mask).sum() else np.nan)

        rows.append({
            "Subgroup": label,
            "n": n_U,
            "O_U": round(O_U, 1) if weighted else int(round(O_U)),
            "E_U": round(E_U, 1),
            "G_U": round(G_U, 1),
            "sd_exact": round(sd_exact, 3),
            "sd_binomial_approx": round(sd_approx, 3),
            "G_star": round(G_star, 2),
            "p_value": round(p_val, 6),
            "Delta_U": round(rate_in - rate_out, 3),
            "Rate_in": round(rate_in, 3),
            "Rate_out": round(rate_out, 3),
        })

    out = pd.DataFrame(rows)
    out["p_fdr"] = np.round(fdr_bh(out["p_value"].values), 6)

    if n_boot > 0:
        boot = _bootstrap_group_sd(df, groups, n_boot, seed, x_cols, y_col, w)
        out["sd_boot"] = [round(boot[l], 3) for l in out["Subgroup"]]
        out["G_star_boot"] = np.where(
            out["sd_boot"] > 0, np.round(out["G_U"] / out["sd_boot"], 2), np.nan)
        out["p_boot"] = np.round(
            2 * stats.norm.sf(np.abs(out["G_star_boot"].astype(float))), 6)
        out["p_boot_fdr"] = np.round(fdr_bh(out["p_boot"].values), 6)

    cols = ["Subgroup", "n", "O_U", "E_U", "G_U", "G_star", "p_value", "p_fdr"]
    tail = [c for c in out.columns if c not in cols]
    return out[cols + tail]


def _bootstrap_group_sd(df, groups, n_boot, seed, x_cols, y_col, w):
    """Sampling SD of G_U from a nonparametric bootstrap.

    Each replicate resamples individuals with replacement, **refits the
    baseline on the resample**, and recomputes G_U = O_U - E_U entirely within
    that resample. This captures three things the analytic null misses:
    sampling variability in O_U, sampling variability in E_U, and the fact that
    pi_hat is estimated from the very data being audited.

    That last point matters more than it looks. Fitting the baseline in-sample
    forces the score equations to hold, so the residuals Z_i - pi_hat_i sum to
    zero over the sample and are partially absorbed within subgroups. The
    Poisson-binomial null treats pi_hat as fixed and known, and therefore
    *overstates* the variance of G_U -- the analytic test is conservative, not
    anti-conservative. The bootstrap recovers the correct scale.

    The resampled subgroup sizes are left to vary, as they would under repeated
    sampling of individuals; no conditioning on |U| is imposed.
    """
    rng = np.random.default_rng(seed)
    n = len(df)
    Z_all = df[y_col].values.astype(float)
    X_all = sm.add_constant(df[list(x_cols)].values.astype(float))
    labels = list(groups)
    masks = {l: np.asarray(groups[l], dtype=bool) for l in labels}
    draws = {l: [] for l in labels}

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Zb, Xb, wb = Z_all[idx], X_all[idx], w[idx]
        try:
            res_b = sm.Logit(Zb, Xb).fit(disp=False, maxiter=200)
        except Exception:
            continue
        pi_b = res_b.predict(Xb)
        for l in labels:
            mb = masks[l][idx]                     # subgroup within the resample
            if not mb.any():
                continue
            draws[l].append(float(np.sum(wb[mb] * (Zb[mb] - pi_b[mb]))))

    return {l: float(np.std(v, ddof=1)) if len(v) > 2 else np.nan
            for l, v in draws.items()}


# ---------------------------------------------------------------------------
# Union metrics via inclusion-exclusion
# ---------------------------------------------------------------------------
def union_metrics_ie(df: pd.DataFrame,
                     pi0: np.ndarray,
                     weights: np.ndarray | None = None,
                     y_col: str = "Z") -> pd.DataFrame:
    """Exact union-level observed/expected counts by inclusion-exclusion.

    Also reports the naive sum over the three singleton groups, which
    double-counts anyone in more than one group and therefore inflates the
    absolute gap.
    """
    Z = df[y_col].values.astype(float)
    pi0 = np.asarray(pi0, dtype=float)
    w = np.ones_like(Z) if weights is None else np.asarray(weights, dtype=float)
    S1, S2, S3 = (df[c].astype(bool).values for c in ("S1", "S2", "S3"))

    def obs(m):
        return float(np.sum(w[m] * Z[m]))

    def exp(m):
        return float(np.sum(w[m] * pi0[m]))

    O1, O2, O3 = obs(S1), obs(S2), obs(S3)
    E1, E2, E3 = exp(S1), exp(S2), exp(S3)
    O12, O13, O23 = obs(S1 & S2), obs(S1 & S3), obs(S2 & S3)
    E12, E13, E23 = exp(S1 & S2), exp(S1 & S3), exp(S2 & S3)
    O123, E123 = obs(S1 & S2 & S3), exp(S1 & S2 & S3)

    rows = [
        ("S1∪S2 (Female or Minority)", O1 + O2 - O12, E1 + E2 - E12),
        ("S1∪S3 (Female or Disabled)", O1 + O3 - O13, E1 + E3 - E13),
        ("S2∪S3 (Minority or Disabled)", O2 + O3 - O23, E2 + E3 - E23),
        ("S1∪S2∪S3 (Any protected)",
         O1 + O2 + O3 - O12 - O13 - O23 + O123,
         E1 + E2 + E3 - E12 - E13 - E23 + E123),
        ("Naïve sum (no IE)", O1 + O2 + O3, E1 + E2 + E3),
    ]
    out = pd.DataFrame(rows, columns=["Union", "O_U", "E_U"])
    out["G_U"] = (out["O_U"] - out["E_U"]).round(1)
    out["E_U"] = out["E_U"].round(1)
    out["O_U"] = out["O_U"].round(1)
    return out


# ---------------------------------------------------------------------------
# Inequality Attribution Score
# ---------------------------------------------------------------------------
def compute_ias(df: pd.DataFrame,
                params: np.ndarray | None = None,
                posterior: Mapping[str, np.ndarray] | None = None) -> dict:
    """Variance decomposition of the structural linear predictor.

    IAS = Var(eta_I) / [Var(eta_I) + Var(eta_M)].

    Note that this denominator is *not* Var(eta): the identity
    Var(eta) = Var(eta_M) + Var(eta_I) + 2 Cov(eta_M, eta_I) leaves a covariance
    term that is non-zero whenever X and S are correlated. The two shares are a
    convention, not a partition. `cov_term`, `var_total` and `ias_on_total` are
    returned so that this can be stated rather than glossed.

    Parameters
    ----------
    params
        Frequentist coefficient vector in :data:`STRUCTURAL_COLS` order,
        intercept first.
    posterior
        Mapping with keys ``alpha`` (L,), ``beta`` (L,4), ``gamma`` (L,3),
        ``delta`` (L,3) giving posterior draws.
    """
    df2 = _add_interactions(df)
    X = df2[["X1", "X2", "X3", "X4"]].values.astype(float)
    S = df2[["S1", "S2", "S3"]].values.astype(float)
    I = df2[["S1S2", "S1S3", "S2S3"]].values.astype(float)

    out: dict = {}

    if params is not None:
        p = np.asarray(params, dtype=float)
        eta_M = p[0] + X @ p[1:5]
        eta_I = S @ p[5:8] + I @ p[8:11]
        out.update(_decompose(eta_M, eta_I, prefix="freq_"))
        out["ias_freq"] = out["freq_ias"]

    if posterior is not None:
        a = np.asarray(posterior["alpha"]).reshape(-1)
        b = np.asarray(posterior["beta"]).reshape(len(a), 4)
        g = np.asarray(posterior["gamma"]).reshape(len(a), 3)
        dl = np.asarray(posterior["delta"]).reshape(len(a), 3)
        # The per-draw variances are computed in closed form from the design
        # covariance matrices rather than by materialising the (L, n) linear
        # predictors. For draw l, eta_M = alpha + X b_l and eta_I = V c_l with
        # V = [S, I], so Var_i(eta_M) = b_l' C_XX b_l, Var_i(eta_I) = c_l' C_VV
        # c_l and Cov_i(eta_M, eta_I) = b_l' C_XV c_l, where C_.. are the sample
        # covariance matrices of the design columns. This is algebraically exact
        # (the intercept drops out of a variance) and needs 4x4, 6x6 and 4x6
        # matrices instead of L x n floats -- at n = 173,791 and L = 4,000 the
        # direct form asks for 5.2 GiB per array.
        V = np.hstack([S, I])                     # (n, 6)
        c = np.hstack([g, dl])                    # (L, 6)
        n_obs = X.shape[0]
        Xc = X - X.mean(axis=0)
        Vc = V - V.mean(axis=0)
        C_XX = (Xc.T @ Xc) / (n_obs - 1)
        C_VV = (Vc.T @ Vc) / (n_obs - 1)
        C_XV = (Xc.T @ Vc) / (n_obs - 1)
        vM = np.einsum("li,ij,lj->l", b, C_XX, b)
        vI = np.einsum("li,ij,lj->l", c, C_VV, c)
        cov = np.einsum("li,ij,lj->l", b, C_XV, c)
        denom = vM + vI
        ias_post = np.where(denom > 0, vI / denom, 0.0)
        out["ias_post"] = ias_post
        out["post_cov_term"] = cov
        out["post_cov_share"] = 2 * cov / (denom + 2 * cov)

    return out


def _decompose(eta_M: np.ndarray, eta_I: np.ndarray, prefix: str = "") -> dict:
    vM = float(np.var(eta_M, ddof=1))
    vI = float(np.var(eta_I, ddof=1))
    cov = float(np.cov(eta_M, eta_I, ddof=1)[0, 1])
    v_total = float(np.var(eta_M + eta_I, ddof=1))
    denom = vM + vI
    return {
        f"{prefix}var_M": vM,
        f"{prefix}var_I": vI,
        f"{prefix}cov_term": 2 * cov,
        f"{prefix}var_total": v_total,
        f"{prefix}ias": vI / denom if denom > 0 else 0.0,
        f"{prefix}ias_on_total": vI / v_total if v_total > 0 else 0.0,
        f"{prefix}cov_share_of_total": (2 * cov / v_total) if v_total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Posterior summaries
# ---------------------------------------------------------------------------
def equal_tailed_interval(draws: np.ndarray, ci_prob: float = CI_PROB):
    """Equal-tailed credible interval. Named explicitly because this is *not*
    an HDI, and the two were previously reported under one label."""
    lo = (1.0 - ci_prob) / 2.0 * 100.0
    return (float(np.percentile(draws, lo)),
            float(np.percentile(draws, 100.0 - lo)))


def posterior_summary(idata, ci_prob: float = CI_PROB,
                      var_names=("alpha", "beta", "gamma", "delta"),
                      names: Sequence[str] = tuple(STRUCTURAL_NAMES)) -> pd.DataFrame:
    """ArviZ summary at an explicit interval mass, with HDI columns labelled.

    ArviZ defaults to 0.94; every interval in this project is 0.95 and the
    column names say so, so that the manuscript cannot quietly disagree.
    """
    import arviz as az

    # ArviZ changed this API twice, and each change can silently alter what the
    # interval *is*:
    #   * the mass: hdi_prob -> ci_prob, both defaulting to 0.94, which is what
    #     produced 94% intervals under a 95% label in the first version of this
    #     project;
    #   * the kind: newer ArviZ defaults ci_kind to "eti" and returns columns
    #     named eti<pct>_lb/_ub, so code written against the old API quietly
    #     receives equal-tailed intervals where it asked for highest-density
    #     ones. The manuscript reports HDIs, so that substitution would make
    #     the paper and a reader's re-run disagree in kind, not just in digits.
    # Ask for an HDI explicitly under whichever signature is present, then
    # verify we were actually given one.
    attempts = ({"ci_prob": ci_prob, "ci_kind": "hdi"},   # newer ArviZ
                {"hdi_prob": ci_prob},                    # ArviZ <= 0.2x
                {"ci_prob": ci_prob})                     # newer, kind unsupported
    summary = None
    for kwargs in attempts:
        try:
            summary = az.summary(idata, var_names=list(var_names), **kwargs)
            break
        except TypeError:
            continue
    if summary is None:  # pragma: no cover
        raise RuntimeError("Could not set the interval mass on az.summary; "
                           "refusing to emit an interval of unknown width.")

    pct = int(round(ci_prob * 100))
    # Old ArviZ names the columns hdi_2.5% / hdi_97.5%; ArviZ >= 1.0 names them
    # hdi95_lb / hdi95_ub (no underscore after "hdi"), so match the bare prefix.
    lo_hi = [c for c in summary.columns
             if c.startswith(("hdi", "ci_", "eti"))]
    if len(lo_hi) != 2:  # pragma: no cover
        raise RuntimeError(
            f"Expected exactly two interval columns from az.summary, got "
            f"{lo_hi!r}. Refusing to emit an interval of unknown provenance.")
    if any("eti" in c for c in lo_hi):  # pragma: no cover
        raise RuntimeError(
            f"az.summary returned equal-tailed intervals ({lo_hi!r}) when a "
            f"highest-density interval was requested. The manuscript reports "
            f"HDIs, so this would silently change what is published. Install "
            f"an ArviZ whose summary() accepts ci_kind='hdi' or hdi_prob "
            f"(validated: arviz 0.23.4).")
    summary = summary.rename(columns={lo_hi[0]: f"hdi_{pct}_lo",
                                      lo_hi[1]: f"hdi_{pct}_hi"})
    if names and len(names) == len(summary):
        summary.index = list(names)
    return summary


# ---------------------------------------------------------------------------
# Macro emission, so the manuscript can be regenerated rather than hand-typed
# ---------------------------------------------------------------------------
def write_macros(path: str, macros: Mapping[str, object]) -> None:
    """Write \\newcommand definitions for every reported quantity.

    The manuscript's numbers should come from here, never from transcription.
    """
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Auto-generated. Do not edit by hand.\n")
        for key in sorted(macros):
            fh.write(f"\\newcommand{{\\{key}}}{{{macros[key]}}}\n")
