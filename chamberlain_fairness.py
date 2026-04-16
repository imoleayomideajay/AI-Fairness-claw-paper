"""
chamberlain_fairness.py
=======================
Full reproducible Python implementation of:

  "Extending Chamberlain's Law for AI Fairness:
   A Probabilistic Framework for Quantifying Structural Disparities
   in Algorithmic Decision-Making"

Produces all figures and tables reported in the manuscript.

Dependencies: numpy, pandas, scipy, statsmodels, scikit-learn,
              matplotlib, seaborn, pymc, arviz
"""

# ── Standard library ──────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")

# ── Numerical / data ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy import stats

# ── Statistical models ────────────────────────────────────────────────────
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

# ── Bayesian / MCMC ───────────────────────────────────────────────────────
import pymc as pm
import arviz as az

# ── Visualisation ─────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── Output directories ────────────────────────────────────────────────────
os.makedirs("figures", exist_ok=True)
os.makedirs("tables",  exist_ok=True)

# ── Global random seed ────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)

# ─────────────────────────────────────────────────────────────────────────
# 1. SIMULATE DATA
# ─────────────────────────────────────────────────────────────────────────

def simulate_data(n=3000, scenario=3, seed=SEED):
    """
    Simulate a hiring recommendation AI audit dataset.

    Parameters
    ----------
    n        : sample size
    scenario : 1=no bias, 2=marginal bias, 3=intersectional bias,
               4=proxy-feature bias, 5=error-rate bias
    seed     : random seed

    Returns
    -------
    df : pd.DataFrame with columns
         S1 (female), S2 (minority), S3 (disabled),
         X1 (education), X2 (experience), X3 (test_score), X4 (interview),
         Z  (audit outcome / positive recommendation),
         Y  (ground truth qualification)
    """
    rng_local = np.random.default_rng(seed)

    # ── Protected attributes ──────────────────────────────────────────────
    S1 = rng_local.binomial(1, 0.48, n)   # female
    S2 = rng_local.binomial(1, 0.30, n)   # minority
    S3 = rng_local.binomial(1, 0.12, n)   # disabled

    # ── Legitimate predictors with mild structural correlations ───────────
    # X1: education  (slightly lower for minority in reality)
    X1 = rng_local.normal(0, 1, n) - 0.15 * S2 + 0.04 * rng_local.normal(0,1,n)
    # X2: experience (slightly lower for female)
    X2 = rng_local.normal(0, 1, n) - 0.10 * S1 + 0.25 * X1 / 5 + 0.04 * rng_local.normal(0,1,n)
    # X3: test score (slightly lower for disabled)
    X3 = rng_local.normal(0, 1, n) - 0.10 * S3 + 0.04 * rng_local.normal(0,1,n)
    # X4: interview score
    X4 = rng_local.normal(0, 1, n) + 0.04 * rng_local.normal(0,1,n)

    # Standardise predictors
    for arr in [X1, X2, X3, X4]:
        arr -= arr.mean(); arr /= arr.std()

    # ── Common logistic model parameters ─────────────────────────────────
    alpha  = -0.30
    beta   = np.array([0.70, 0.50, 0.60, 0.40])
    X_mat  = np.column_stack([X1, X2, X3, X4])
    eta_M  = alpha + X_mat @ beta            # merit component

    # ── Scenario-specific bias ────────────────────────────────────────────
    if scenario == 1:
        # No bias
        eta_I = np.zeros(n)

    elif scenario == 2:
        # Marginal bias: main effects only
        gamma = np.array([-0.40, -0.50, -0.38])
        eta_I = gamma[0]*S1 + gamma[1]*S2 + gamma[2]*S3

    elif scenario == 3:
        # Intersectional bias: main effects + S1*S2 interaction
        gamma = np.array([-0.40, -0.50, -0.38])
        delta_12 = -0.70
        eta_I = (gamma[0]*S1 + gamma[1]*S2 + gamma[2]*S3
                 + delta_12 * S1 * S2)

    elif scenario == 4:
        # Proxy-feature bias: amplify beta_1 (education correlates with S2)
        # No direct identity terms; bias flows through X1 -> S2 correlation
        eta_I = np.zeros(n)
        # Artificially amplify education coefficient as a proxy
        eta_M = alpha + 1.4*X1 + beta[1]*X2 + beta[2]*X3 + beta[3]*X4

    elif scenario == 5:
        # Error-rate bias: asymmetric false-negative for minority
        gamma = np.array([-0.20, -0.30, -0.20])
        eta_I = gamma[0]*S1 + gamma[1]*S2 + gamma[2]*S3
    else:
        raise ValueError(f"Unknown scenario {scenario}")

    eta = eta_M + eta_I
    p_z = 1 / (1 + np.exp(-eta))

    # Ground truth Y: unbiased qualification based on merit + noise
    p_y = 1 / (1 + np.exp(-(eta_M + rng_local.normal(0, 0.3, n))))
    Y   = rng_local.binomial(1, p_y)

    # Algorithmic decision Z
    Z   = rng_local.binomial(1, p_z)

    # For scenario 5: post-hoc inflate false-negative rate for minority
    if scenario == 5:
        fn_mask = (Y == 1) & (S2 == 1) & (Z == 1)
        flip    = rng_local.binomial(1, 0.20, fn_mask.sum())
        Z[fn_mask] = np.where(flip == 1, 0, Z[fn_mask])

    df = pd.DataFrame({
        "S1": S1, "S2": S2, "S3": S3,
        "X1": X1, "X2": X2, "X3": X3, "X4": X4,
        "eta_M": eta_M, "eta_I": eta_I,
        "Y": Y, "Z": Z
    })
    return df


# ─────────────────────────────────────────────────────────────────────────
# 2. FIT BASELINE (CHAMBERLAIN) MODEL
# ─────────────────────────────────────────────────────────────────────────

def fit_baseline_model(df):
    """
    Fit logistic regression on legitimate predictors only (X1–X4).
    Returns fitted statsmodels result and predicted probabilities pi_0.
    """
    X = sm.add_constant(df[["X1","X2","X3","X4"]].values)
    y = df["Z"].values
    model = sm.Logit(y, X)
    result = model.fit(disp=False)
    pi0 = result.predict(X)
    return result, pi0


# ─────────────────────────────────────────────────────────────────────────
# 3. COMPUTE GROUP FAIRNESS METRICS
# ─────────────────────────────────────────────────────────────────────────

def compute_group_fairness_metrics(df, pi0):
    """
    Compute observed count, expected count, fairness gap, standardised gap,
    and conditional rate disparity for each group and key intersections.

    Returns a DataFrame of fairness metrics.
    """
    Z = df["Z"].values

    groups = {
        "Female (S1)":              df["S1"].astype(bool),
        "Minority (S2)":            df["S2"].astype(bool),
        "Disabled (S3)":            df["S3"].astype(bool),
        "Female ∩ Minority":        (df["S1"] & df["S2"]).astype(bool),
        "Female ∩ Disabled":        (df["S1"] & df["S3"]).astype(bool),
        "Minority ∩ Disabled":      (df["S2"] & df["S3"]).astype(bool),
        "F ∩ M ∩ D":               (df["S1"] & df["S2"] & df["S3"]).astype(bool),
    }

    rows = []
    for label, mask in groups.items():
        idx = mask.values
        O_U = Z[idx].sum()
        E_U = pi0[idx].sum()
        G_U = O_U - E_U
        # Standardised gap
        denom = np.sqrt(E_U * (1 - E_U / idx.sum()))
        G_star = G_U / denom if denom > 0 else np.nan
        p_val = 2 * stats.norm.sf(abs(G_star))
        # Conditional rate disparity
        rate_in  = Z[idx].mean()
        rate_out = Z[~idx].mean()
        delta    = rate_in - rate_out
        rows.append({
            "Subgroup":  label,
            "n":         idx.sum(),
            "O_U":       int(O_U),
            "E_U":       round(E_U, 1),
            "G_U":       round(G_U, 1),
            "G_star":    round(G_star, 2),
            "p_value":   round(p_val, 4),
            "Delta_U":   round(delta, 3),
            "Rate_in":   round(rate_in, 3),
            "Rate_out":  round(rate_out, 3),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────
# 4. FIT FREQUENTIST STRUCTURAL MODEL
# ─────────────────────────────────────────────────────────────────────────

def fit_frequentist_model(df):
    """
    Fit structural logistic regression with legitimate predictors,
    protected-group main effects, and pairwise interactions.
    """
    df2 = df.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]

    cols = ["X1","X2","X3","X4","S1","S2","S3","S1S2","S1S3","S2S3"]
    X = sm.add_constant(df2[cols].values)
    y = df2["Z"].values

    model  = sm.Logit(y, X)
    result = model.fit(disp=False)
    return result, df2


def summarise_frequentist(result):
    """Return a clean coefficient table with ORs and 95% CIs."""
    params = result.params
    conf   = result.conf_int()
    pvals  = result.pvalues
    names  = ["Intercept","Education","Experience","Test score",
              "Interview","Female","Minority","Disabled",
              "Female×Minority","Female×Disabled","Minority×Disabled"]

    rows = []
    for i, name in enumerate(names):
        rows.append({
            "Parameter": name,
            "Estimate":  round(params[i], 3),
            "OR":        round(np.exp(params[i]), 2),
            "CI_lo":     round(np.exp(conf.iloc[i, 0]), 2),
            "CI_hi":     round(np.exp(conf.iloc[i, 1]), 2),
            "p_value":   round(pvals[i], 4),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────
# 5. FIT BAYESIAN LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────────────────

def fit_bayesian_model(df, n_draws=2000, n_tune=2000, seed=SEED):
    """
    Fit Bayesian logistic regression with weakly informative priors.
    Returns PyMC InferenceData object.
    """
    df2 = df.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]

    X_cols = ["X1","X2","X3","X4"]
    S_cols = ["S1","S2","S3"]
    I_cols = ["S1S2","S1S3","S2S3"]

    X_data = df2[X_cols].values.astype(float)
    S_data = df2[S_cols].values.astype(float)
    I_data = df2[I_cols].values.astype(float)
    Z_data = df2["Z"].values.astype(int)

    with pm.Model() as model:
        # Priors
        alpha  = pm.Normal("alpha",  mu=0, sigma=2)
        beta   = pm.Normal("beta",   mu=0, sigma=1, shape=4)
        gamma  = pm.Normal("gamma",  mu=0, sigma=1, shape=3)
        delta  = pm.Normal("delta",  mu=0, sigma=0.5, shape=3)

        # Linear predictor
        eta_M  = alpha + pm.math.dot(X_data, beta)
        eta_I  = pm.math.dot(S_data, gamma) + pm.math.dot(I_data, delta)
        eta    = eta_M + eta_I

        # Likelihood
        p      = pm.Deterministic("p", pm.math.sigmoid(eta))
        _      = pm.Bernoulli("Z_obs", p=p, observed=Z_data)

        # Sample
        idata = pm.sample(
            draws=n_draws,
            tune=n_tune,
            chains=4,
            random_seed=seed,
            target_accept=0.90,
            progressbar=True,
            return_inferencedata=True,
        )

    return idata


def summarise_bayesian(idata):
    """Return posterior summary table for key parameters."""
    summary = az.summary(
        idata,
        var_names=["alpha","beta","gamma","delta"],
        hdi_prob=0.94,
    )
    # Rename for clarity
    param_names = (
        ["alpha"]
        + [f"beta[{i}]" for i in range(4)]
        + [f"gamma[{i}]" for i in range(3)]
        + [f"delta[{i}]" for i in range(3)]
    )
    readable = (
        ["Intercept","Education","Experience","Test score","Interview",
         "Female","Minority","Disabled",
         "Female×Minority","Female×Disabled","Minority×Disabled"]
    )
    summary.index = readable
    return summary


# ─────────────────────────────────────────────────────────────────────────
# 6. COMPUTE INEQUALITY ATTRIBUTION SCORE (IAS)
# ─────────────────────────────────────────────────────────────────────────

def compute_ias(df, freq_result=None, idata=None):
    """
    Compute IAS from the frequentist coefficients and (optionally)
    from the Bayesian posterior.

    Returns
    -------
    ias_freq : scalar
    ias_post : np.ndarray of posterior IAS values (if idata provided)
    """
    df2 = df.copy()
    df2["S1S2"] = df2["S1"] * df2["S2"]
    df2["S1S3"] = df2["S1"] * df2["S3"]
    df2["S2S3"] = df2["S2"] * df2["S3"]

    # ── Frequentist IAS ───────────────────────────────────────────────────
    if freq_result is not None:
        params = freq_result.params   # intercept + 4 X + 3 S + 3 interaction
        alpha_f  = params[0]
        beta_f   = params[1:5]
        gamma_f  = params[5:8]
        delta_f  = params[8:11]

        X_mat = df2[["X1","X2","X3","X4"]].values
        S_mat = df2[["S1","S2","S3"]].values
        I_mat = df2[["S1S2","S1S3","S2S3"]].values

        eta_M_f = alpha_f + X_mat @ beta_f
        eta_I_f = S_mat @ gamma_f + I_mat @ delta_f

        var_M = np.var(eta_M_f, ddof=1)
        var_I = np.var(eta_I_f, ddof=1)
        ias_freq = var_I / (var_I + var_M) if (var_I + var_M) > 0 else 0.0
    else:
        ias_freq = None

    # ── Bayesian IAS (over posterior draws) ───────────────────────────────
    if idata is not None:
        posterior = idata.posterior
        # Stack all chains
        alpha_p  = posterior["alpha"].values.reshape(-1)           # (L,)
        beta_p   = posterior["beta"].values.reshape(-1, 4)         # (L,4)
        gamma_p  = posterior["gamma"].values.reshape(-1, 3)        # (L,3)
        delta_p  = posterior["delta"].values.reshape(-1, 3)        # (L,3)

        X_mat = df2[["X1","X2","X3","X4"]].values
        S_mat = df2[["S1","S2","S3"]].values
        I_mat = df2[["S1S2","S1S3","S2S3"]].values

        ias_post = np.empty(len(alpha_p))
        for l in range(len(alpha_p)):
            eta_M_l = alpha_p[l] + X_mat @ beta_p[l]
            eta_I_l = S_mat @ gamma_p[l] + I_mat @ delta_p[l]
            var_M_l = np.var(eta_M_l, ddof=1)
            var_I_l = np.var(eta_I_l, ddof=1)
            denom   = var_I_l + var_M_l
            ias_post[l] = var_I_l / denom if denom > 0 else 0.0
    else:
        ias_post = None

    return ias_freq, ias_post


# ─────────────────────────────────────────────────────────────────────────
# 7. INCLUSION–EXCLUSION UNION METRICS
# ─────────────────────────────────────────────────────────────────────────

def compute_union_metrics_pie(df, pi0):
    """
    Apply inclusion–exclusion to compute union-level O, E, G for:
    S1∪S2, S1∪S3, S2∪S3, S1∪S2∪S3.
    Also reports the naïve (no-IE) sum for comparison.
    """
    Z   = df["Z"].values
    S1, S2, S3 = df["S1"].values, df["S2"].values, df["S3"].values

    def obs(mask): return Z[mask.astype(bool)].sum()
    def exp(mask): return pi0[mask.astype(bool)].sum()

    # Individual
    O1 = obs(S1);    E1 = exp(S1)
    O2 = obs(S2);    E2 = exp(S2)
    O3 = obs(S3);    E3 = exp(S3)

    # Pairwise intersections
    O12 = obs(S1*S2); E12 = exp(S1*S2)
    O13 = obs(S1*S3); E13 = exp(S1*S3)
    O23 = obs(S2*S3); E23 = exp(S2*S3)

    # Triple intersection
    O123 = obs(S1*S2*S3); E123 = exp(S1*S2*S3)

    # Unions via IE
    O_12  = O1+O2 - O12;           E_12  = E1+E2 - E12
    O_13  = O1+O3 - O13;           E_13  = E1+E3 - E13
    O_23  = O2+O3 - O23;           E_23  = E2+E3 - E23
    O_123 = O1+O2+O3 - O12-O13-O23 + O123
    E_123 = E1+E2+E3 - E12-E13-E23 + E123

    # Naïve (without IE)
    O_naive = O1+O2+O3
    E_naive = E1+E2+E3

    rows = [
        ("S1∪S2 (Female or Minority)", O_12,  E_12),
        ("S1∪S3 (Female or Disabled)", O_13,  E_13),
        ("S2∪S3 (Minority or Disabled)",O_23,  E_23),
        ("S1∪S2∪S3 (Any protected)",   O_123, E_123),
        ("Naïve sum (no IE)",           O_naive, E_naive),
    ]

    result = pd.DataFrame(rows, columns=["Union","O_U","E_U"])
    result["G_U"] = result["O_U"] - result["E_U"]
    result["E_U"] = result["E_U"].round(1)
    result["G_U"] = result["G_U"].round(1)
    return result


# ─────────────────────────────────────────────────────────────────────────
# 8. GENERATE FIGURES
# ─────────────────────────────────────────────────────────────────────────

def generate_figures(df_s3, pi0_s3, fm_metrics_s3, freq_result_s3,
                     idata_s3, ias_all, union_metrics_s3):
    """
    Produce and save all publication-quality figures.
    """
    PALETTE = sns.color_palette("colorblind", 8)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size":    11,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    # ── Figure 1: Posterior forest plot ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    summary = az.summary(idata_s3, var_names=["gamma","delta"], hdi_prob=0.94)
    labels  = ["Female (γ₁)", "Minority (γ₂)", "Disabled (γ₃)",
               "F×M (δ₁₂)", "F×D (δ₁₃)", "M×D (δ₂₃)"]
    means   = summary["mean"].values
    lo      = summary["hdi_3%"].values
    hi      = summary["hdi_97%"].values
    y_pos   = np.arange(len(labels))

    colors  = [PALETTE[1] if hi[i] < 0 else
               PALETTE[2] if lo[i] > 0 else PALETTE[7]
               for i in range(len(labels))]

    ax.barh(y_pos, means, left=0, height=0.5,
            color=[c for c in colors], alpha=0.7, zorder=3)
    ax.errorbar(means, y_pos,
                xerr=[means - lo, hi - means],
                fmt="none", color="black", capsize=4, linewidth=1.5, zorder=4)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Posterior mean log-odds coefficient (94% HDI)")
    ax.set_title("Figure 1: Bayesian posterior estimates – structural identity effects")
    plt.tight_layout()
    plt.savefig("figures/fig1_forest_plot.pdf", bbox_inches="tight")
    plt.savefig("figures/fig1_forest_plot.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 2: Observed vs expected bar chart ───────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    groups  = fm_metrics_s3["Subgroup"].values
    O_vals  = fm_metrics_s3["O_U"].values
    E_vals  = fm_metrics_s3["E_U"].values
    x       = np.arange(len(groups))
    w       = 0.35

    bars1 = ax.bar(x - w/2, E_vals, w, label="Expected (baseline)",
                   color=PALETTE[0], alpha=0.85)
    bars2 = ax.bar(x + w/2, O_vals, w, label="Observed",
                   color=PALETTE[3], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Figure 2: Observed vs. expected counts by subgroup (Scenario 3)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("figures/fig2_obs_exp.pdf", bbox_inches="tight")
    plt.savefig("figures/fig2_obs_exp.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 3: Union vs complement fairness gap ─────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    union_labels = union_metrics_s3["Union"].values[:-1]   # drop naïve row
    G_vals       = union_metrics_s3["G_U"].values[:-1]
    colors_u     = [PALETTE[3] if g < 0 else PALETTE[2] for g in G_vals]
    y_u          = np.arange(len(union_labels))
    ax.barh(y_u, G_vals, color=colors_u, alpha=0.80)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_u)
    ax.set_yticklabels(union_labels, fontsize=9)
    ax.set_xlabel("Fairness gap G_U = O_U – E_U")
    ax.set_title("Figure 3: Union-level fairness gaps (inclusion–exclusion corrected)")
    plt.tight_layout()
    plt.savefig("figures/fig3_union_gaps.pdf", bbox_inches="tight")
    plt.savefig("figures/fig3_union_gaps.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 4: IAS summary plot (posterior density + scenario bars) ─────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: posterior density for IAS under Scenario 3
    ias_freq_s3, ias_post_s3 = ias_all[3]
    ax = axes[0]
    ax.hist(ias_post_s3, bins=60, density=True,
            color=PALETTE[4], alpha=0.75, edgecolor="white")
    ax.axvline(ias_freq_s3, color=PALETTE[3], linewidth=2, linestyle="--",
               label=f"Frequentist IAS = {ias_freq_s3:.3f}")
    ax.axvline(np.mean(ias_post_s3), color="black", linewidth=1.5,
               label=f"Posterior mean = {np.mean(ias_post_s3):.3f}")
    lo95 = np.percentile(ias_post_s3, 2.5)
    hi95 = np.percentile(ias_post_s3, 97.5)
    ax.axvspan(lo95, hi95, alpha=0.15, color=PALETTE[4])
    ax.set_xlabel("IAS")
    ax.set_ylabel("Density")
    ax.set_title("IAS posterior – Scenario 3 (intersectional bias)")
    ax.legend(fontsize=8)

    # Right: IAS bar chart across all scenarios
    scenario_labels = ["S1: No bias", "S2: Marginal", "S3: Intersectional",
                       "S4: Proxy", "S5: Error-rate"]
    ias_freq_vals   = [ias_all[k][0] for k in range(1, 6)]
    ias_post_means  = [np.mean(ias_all[k][1]) for k in range(1, 6)]
    ias_post_lo     = [np.percentile(ias_all[k][1], 2.5) for k in range(1, 6)]
    ias_post_hi     = [np.percentile(ias_all[k][1], 97.5) for k in range(1, 6)]

    ax2 = axes[1]
    x_s = np.arange(5)
    ax2.bar(x_s, ias_freq_vals, width=0.4, color=PALETTE[0], alpha=0.85,
            label="Frequentist IAS")
    ax2.errorbar(x_s, ias_post_means,
                 yerr=[np.array(ias_post_means)-np.array(ias_post_lo),
                       np.array(ias_post_hi)-np.array(ias_post_means)],
                 fmt="o", color=PALETTE[3], capsize=4, label="Posterior mean ± 95% CI")
    ax2.set_xticks(x_s)
    ax2.set_xticklabels(scenario_labels, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("IAS")
    ax2.set_title("IAS by simulation scenario")
    ax2.legend(fontsize=8)
    ax2.set_ylim(0, 0.45)

    plt.suptitle("Figure 4: Inequality Attribution Score", y=1.01)
    plt.tight_layout()
    plt.savefig("figures/fig4_ias.pdf", bbox_inches="tight")
    plt.savefig("figures/fig4_ias.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── Figure 5: Scenario comparison – F∩M fairness gap ──────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    scenario_labels_short = ["No bias", "Marginal", "Intersectional",
                              "Proxy", "Error-rate"]
    gaps = []
    for sc in range(1, 6):
        df_sc    = simulate_data(n=3000, scenario=sc, seed=SEED)
        _, pi0sc = fit_baseline_model(df_sc)
        mask_fm  = (df_sc["S1"] == 1) & (df_sc["S2"] == 1)
        O_fm     = df_sc.loc[mask_fm, "Z"].sum()
        E_fm     = pi0sc[mask_fm].sum()
        gaps.append(O_fm - E_fm)

    colors_s = [PALETTE[3] if g < 0 else PALETTE[2] for g in gaps]
    ax.bar(scenario_labels_short, gaps, color=colors_s, alpha=0.80)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Fairness gap G (Female ∩ Minority)")
    ax.set_title("Figure 5: Female×Minority fairness gap across scenarios")
    for i, g in enumerate(gaps):
        ax.text(i, g - 1 if g < 0 else g + 0.5, f"{g:.0f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("figures/fig5_scenario_comparison.pdf", bbox_inches="tight")
    plt.savefig("figures/fig5_scenario_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("All figures saved to ./figures/")


# ─────────────────────────────────────────────────────────────────────────
# 9. EXPORT TABLES
# ─────────────────────────────────────────────────────────────────────────

def export_tables(df_s3, fm_metrics_s3, freq_table_s3,
                  bayes_summary_s3, ias_table, union_metrics_s3):
    """Save all tables as CSV (and LaTeX snippets)."""

    # ── Table 1: Dataset summary ──────────────────────────────────────────
    summary_rows = []
    for col in ["X1","X2","X3","X4","S1","S2","S3","Z"]:
        summary_rows.append({
            "Variable": col,
            "Mean": round(df_s3[col].mean(), 3),
            "SD":   round(df_s3[col].std(),  3),
            "Min":  round(df_s3[col].min(),  3),
            "Max":  round(df_s3[col].max(),  3),
        })
    pd.DataFrame(summary_rows).to_csv("tables/table1_summary.csv", index=False)

    # ── Table 2: Observed vs expected ─────────────────────────────────────
    fm_metrics_s3.to_csv("tables/table2_obs_exp.csv", index=False)

    # ── Table 3: Frequentist model ────────────────────────────────────────
    freq_table_s3.to_csv("tables/table3_frequentist.csv", index=False)

    # ── Table 4: Bayesian posterior summary ───────────────────────────────
    bayes_summary_s3.to_csv("tables/table4_bayesian.csv")

    # ── Table 5: IAS ─────────────────────────────────────────────────────
    ias_table.to_csv("tables/table5_ias.csv", index=False)

    # ── Table 6: Union metrics ────────────────────────────────────────────
    union_metrics_s3.to_csv("tables/table6_union.csv", index=False)

    print("All tables saved to ./tables/")


# ─────────────────────────────────────────────────────────────────────────
# 10. MAIN ORCHESTRATION
# ─────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Chamberlain Fairness Framework – Full Analysis")
    print("=" * 60)

    # ── Scenario 3: Primary analysis ─────────────────────────────────────
    print("\n[1/7] Simulating data (Scenario 3: Intersectional Bias)...")
    df_s3 = simulate_data(n=3000, scenario=3, seed=SEED)
    print(f"  n={len(df_s3)}, Z rate={df_s3['Z'].mean():.3f}")

    # ── Baseline model ────────────────────────────────────────────────────
    print("\n[2/7] Fitting Chamberlain baseline model...")
    base_result_s3, pi0_s3 = fit_baseline_model(df_s3)
    auc_base = roc_auc_score(df_s3["Z"], pi0_s3)
    print(f"  Baseline AUC = {auc_base:.3f}")

    # ── Fairness metrics ──────────────────────────────────────────────────
    print("\n[3/7] Computing group fairness metrics...")
    fm_metrics_s3 = compute_group_fairness_metrics(df_s3, pi0_s3)
    print(fm_metrics_s3[["Subgroup","O_U","E_U","G_U","G_star","p_value"]].to_string(index=False))

    # ── Frequentist structural model ──────────────────────────────────────
    print("\n[4/7] Fitting frequentist structural model...")
    freq_result_s3, df_s3_ext = fit_frequentist_model(df_s3)
    freq_table_s3  = summarise_frequentist(freq_result_s3)
    auc_struct     = roc_auc_score(df_s3["Z"], freq_result_s3.predict())
    print(f"  Structural AUC = {auc_struct:.3f}")
    print(freq_table_s3[["Parameter","Estimate","OR","p_value"]].to_string(index=False))

    # ── Bayesian model ────────────────────────────────────────────────────
    print("\n[5/7] Fitting Bayesian logistic regression (this may take a few minutes)...")
    idata_s3       = fit_bayesian_model(df_s3, n_draws=2000, n_tune=2000, seed=SEED)
    bayes_summary_s3 = summarise_bayesian(idata_s3)
    rhat_max = bayes_summary_s3["r_hat"].max()
    print(f"  Max R-hat = {rhat_max:.4f}  (target < 1.01)")
    print(bayes_summary_s3[["mean","sd","hdi_3%","hdi_97%","r_hat"]].to_string())

    # ── IAS across all scenarios ──────────────────────────────────────────
    print("\n[6/7] Computing IAS across all scenarios...")
    ias_all  = {}
    ias_rows = []
    for sc in range(1, 6):
        print(f"  Scenario {sc}...")
        df_sc      = simulate_data(n=3000, scenario=sc, seed=SEED)
        fr_sc, _   = fit_frequentist_model(df_sc)
        # Lightweight Bayesian (fewer draws) for IAS computation
        id_sc      = fit_bayesian_model(df_sc, n_draws=1000, n_tune=1000, seed=SEED)
        ias_f, ias_p = compute_ias(df_sc, freq_result=fr_sc, idata=id_sc)
        ias_all[sc] = (ias_f, ias_p)
        ias_rows.append({
            "Scenario": sc,
            "Label":    ["No bias","Marginal","Intersectional","Proxy","Error-rate"][sc-1],
            "IAS_freq": round(ias_f, 3),
            "IAS_post_mean": round(float(np.mean(ias_p)), 3),
            "IAS_post_lo":   round(float(np.percentile(ias_p, 2.5)), 3),
            "IAS_post_hi":   round(float(np.percentile(ias_p, 97.5)), 3),
        })
    ias_table = pd.DataFrame(ias_rows)
    print(ias_table.to_string(index=False))

    # ── Inclusion–exclusion union metrics ─────────────────────────────────
    print("\n[6b/7] Inclusion–exclusion union metrics...")
    union_metrics_s3 = compute_union_metrics_pie(df_s3, pi0_s3)
    print(union_metrics_s3.to_string(index=False))

    # ── Figures and tables ────────────────────────────────────────────────
    print("\n[7/7] Generating figures and exporting tables...")
    generate_figures(
        df_s3, pi0_s3, fm_metrics_s3, freq_result_s3,
        idata_s3, ias_all, union_metrics_s3
    )
    export_tables(
        df_s3, fm_metrics_s3, freq_table_s3,
        bayes_summary_s3, ias_table, union_metrics_s3
    )

    # ── Summary of main findings ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY OF MAIN FINDINGS")
    print("=" * 60)
    fm_gfm = fm_metrics_s3[fm_metrics_s3["Subgroup"] == "Female ∩ Minority"].iloc[0]
    print(f"  Female ∩ Minority fairness gap:   {fm_gfm['G_U']:.1f}  (G* = {fm_gfm['G_star']:.2f})")
    print(f"  Frequentist IAS (Scenario 3):     {ias_rows[2]['IAS_freq']:.3f}")
    print(f"  Bayesian IAS 95% HDI (Sc. 3):     ({ias_rows[2]['IAS_post_lo']:.3f}, {ias_rows[2]['IAS_post_hi']:.3f})")
    print(f"  IE-corrected union gap (any prot):{union_metrics_s3.iloc[3]['G_U']:.1f}")
    print(f"  Marginal-only IAS (Scenario 2):   {ias_rows[1]['IAS_freq']:.3f}")
    print("=" * 60)
    print("\nDone. Figures → ./figures/   Tables → ./tables/")


if __name__ == "__main__":
    main()
