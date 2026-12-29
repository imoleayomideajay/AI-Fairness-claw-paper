"""
Unit tests for chamberlain_core.

Run with:  python -m pytest test_chamberlain_core.py -q
(or simply: python test_chamberlain_core.py)

These cover the properties the manuscript's claims depend on:
  * the inclusion-exclusion identity holds exactly on indicator data
  * IAS is zero when there is no identity component, and one when there is no
    merit component
  * the covariance term is reported and the two variance shares do not
    silently claim to partition Var(eta)
  * the exact Poisson-binomial SD is never larger than the binomial-at-average
    approximation (Jensen), which is why the old statistic was conservative
  * G* is approximately standard normal under a correctly specified no-bias
    baseline
  * FDR adjustment is monotone, >= raw p, and matches a hand-worked example
"""

import numpy as np
import pandas as pd

import chamberlain_core as core


# ---------------------------------------------------------------- fixtures --
def toy_frame(n=4000, seed=7, bias=0.0):
    rng = np.random.default_rng(seed)
    S1 = rng.binomial(1, 0.48, n)
    S2 = rng.binomial(1, 0.30, n)
    S3 = rng.binomial(1, 0.12, n)
    X = rng.normal(size=(n, 4))
    eta = -0.3 + X @ np.array([0.7, 0.5, 0.6, 0.4]) + bias * S1
    Z = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    return pd.DataFrame({
        "S1": S1, "S2": S2, "S3": S3,
        "X1": X[:, 0], "X2": X[:, 1], "X3": X[:, 2], "X4": X[:, 3],
        "Z": Z,
    })


# ------------------------------------------------------------------- tests --
def test_inclusion_exclusion_identity_is_exact():
    """E over the union must equal the direct sum over union members."""
    df = toy_frame()
    _, pi0 = core.fit_baseline(df)
    u = core.union_metrics_ie(df, pi0).set_index("Union")

    any_mask = (df.S1.astype(bool) | df.S2.astype(bool) | df.S3.astype(bool)).values
    direct_O = df.Z.values[any_mask].sum()
    direct_E = pi0[any_mask].sum()

    ie = u.loc["S1∪S2∪S3 (Any protected)"]
    assert abs(ie["O_U"] - direct_O) < 1e-6
    assert abs(ie["E_U"] - direct_E) < 0.05      # E_U is stored rounded to 0.1
    print("  IE identity exact:", ie["O_U"], "==", direct_O)


def test_naive_sum_overcounts_whenever_groups_overlap():
    df = toy_frame()
    _, pi0 = core.fit_baseline(df)
    u = core.union_metrics_ie(df, pi0).set_index("Union")
    naive = u.loc["Naïve sum (no IE)", "O_U"]
    exact = u.loc["S1∪S2∪S3 (Any protected)", "O_U"]
    assert naive > exact
    print(f"  naive {naive:.0f} > exact {exact:.0f}")


def test_ias_is_zero_without_identity_component():
    df = toy_frame()
    params = np.array([-0.3, 0.7, 0.5, 0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    out = core.compute_ias(df, params=params)
    assert out["ias_freq"] == 0.0
    assert abs(out["freq_cov_term"]) < 1e-12
    print("  IAS with gamma=delta=0:", out["ias_freq"])


def test_ias_is_one_without_merit_component():
    df = toy_frame()
    params = np.array([0.0, 0, 0, 0, 0, -0.4, -0.5, -0.38, -0.7, 0.0, 0.0])
    out = core.compute_ias(df, params=params)
    assert abs(out["ias_freq"] - 1.0) < 1e-12
    print("  IAS with beta=0:", out["ias_freq"])


def test_ias_denominator_is_not_total_variance_when_x_correlates_with_s():
    """The covariance term must be reported, not assumed away."""
    rng = np.random.default_rng(11)
    n = 4000
    S2 = rng.binomial(1, 0.3, n)
    df = pd.DataFrame({
        "S1": rng.binomial(1, 0.48, n),
        "S2": S2,
        "S3": rng.binomial(1, 0.12, n),
        # X1 deliberately shifted by S2, as in the simulation design
        "X1": rng.normal(size=n) - 0.6 * S2,
        "X2": rng.normal(size=n),
        "X3": rng.normal(size=n),
        "X4": rng.normal(size=n),
        "Z": rng.binomial(1, 0.4, n),
    })
    params = np.array([-0.3, 0.7, 0.5, 0.6, 0.4, -0.4, -0.5, -0.38, -0.7, 0, 0])
    out = core.compute_ias(df, params=params)

    lhs = out["freq_var_M"] + out["freq_var_I"] + out["freq_cov_term"]
    assert abs(lhs - out["freq_var_total"]) < 1e-8, "variance identity broken"
    assert abs(out["freq_cov_term"]) > 1e-6, "covariance should be non-zero here"
    assert out["ias_freq"] != out["freq_ias_on_total"]
    print(f"  cov term = {out['freq_cov_term']:+.4f} "
          f"({out['freq_cov_share_of_total']*100:+.1f}% of Var(eta)); "
          f"IAS {out['ias_freq']:.4f} vs on-total {out['freq_ias_on_total']:.4f}")


def test_exact_sd_never_exceeds_binomial_approximation():
    """Jensen: this is why the old G* understated every gap."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        pi = rng.uniform(0.01, 0.99, rng.integers(20, 500))
        exact = core.poisson_binomial_sd(pi)
        approx = core.binomial_approx_sd(pi.sum(), len(pi))
        assert exact <= approx + 1e-9
    print("  exact <= approx over 200 random subgroups")


def test_analytic_g_star_is_conservative_under_no_bias():
    """Calibration check, and the reason the bootstrap exists.

    With no identity effect the analytic G* is centred but *under-dispersed*:
    its SD is well below 1, so the nominal 5% test rejects far less than 5% of
    the time. The cause is that the baseline is fitted in-sample, so the
    residuals Z - pi_hat are constrained and subgroup sums of them are smaller
    than the Poisson-binomial null assumes. The test is therefore conservative
    and this must be stated in the manuscript rather than assumed away.
    """
    stats_out = []
    for rep in range(150):
        df = toy_frame(n=3000, seed=1000 + rep, bias=0.0)
        _, pi0 = core.fit_baseline(df)
        gm = core.group_metrics(df, pi0)
        stats_out.append(gm.set_index("Subgroup").loc["Female (S1)", "G_star"])
    arr = np.array(stats_out, dtype=float)
    rej = float(np.mean(np.abs(arr) > 1.96))
    print(f"  analytic G* under no bias: mean={arr.mean():+.3f} "
          f"sd={arr.std(ddof=1):.3f}; empirical type-I at 5% = {rej*100:.1f}%")
    assert abs(arr.mean()) < 0.25, "G* should be centred under no bias"
    assert arr.std(ddof=1) < 0.95, "expected under-dispersion from in-sample fit"
    assert rej <= 0.05, "analytic test should be conservative, not liberal"


def test_fdr_is_monotone_and_conservative():
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.5]
    adj = core.fdr_bh(p)
    assert np.all(adj >= np.array(p) - 1e-12)
    assert np.all(np.diff(adj) >= -1e-12), "adjusted p must be non-decreasing"
    # hand-check the smallest: 0.001 * 7 / 1 = 0.007
    assert abs(adj[0] - 0.007) < 1e-9
    print("  FDR adjusted:", np.round(adj, 4))


def test_fdr_handles_all_nan():
    out = core.fdr_bh([np.nan, np.nan])
    assert np.all(np.isnan(out))


def test_group_metrics_reports_both_variances_and_fdr():
    df = toy_frame()
    _, pi0 = core.fit_baseline(df)
    gm = core.group_metrics(df, pi0)
    for col in ("G_star", "p_value", "p_fdr", "sd_exact", "sd_binomial_approx"):
        assert col in gm.columns
    assert (gm["sd_exact"] <= gm["sd_binomial_approx"] + 1e-6).all()
    assert (gm["p_fdr"] >= gm["p_value"] - 1e-9).all()
    print("  group_metrics columns present; exact <= approx; FDR >= raw")


def test_weighted_totals_scale_as_expected():
    """Doubling every weight should double O_U and E_U."""
    df = toy_frame(n=2000)
    _, pi0 = core.fit_baseline(df)
    a = core.group_metrics(df, pi0, weights=np.ones(len(df)))
    b = core.group_metrics(df, pi0, weights=2 * np.ones(len(df)))
    ra = a.set_index("Subgroup").loc["Female (S1)"]
    rb = b.set_index("Subgroup").loc["Female (S1)"]
    assert abs(rb["O_U"] - 2 * ra["O_U"]) < 0.5
    assert abs(rb["E_U"] - 2 * ra["E_U"]) < 0.5
    print("  weighted totals scale linearly")


def test_bootstrap_recovers_the_true_sampling_sd():
    """The bootstrap SD should track the SD of G_U across independent datasets.

    It should also come in below the analytic Poisson-binomial SD, because the
    analytic null ignores the in-sample fitting of the baseline.
    """
    # truth: SD of G_U across 120 independently generated datasets
    truth = []
    for rep in range(120):
        d = toy_frame(n=3000, seed=4000 + rep, bias=0.0)
        _, p0 = core.fit_baseline(d)
        m = d.S1.astype(bool).values
        truth.append(float(np.sum(d.Z.values[m] - p0[m])))
    sd_truth = float(np.std(truth, ddof=1))

    df = toy_frame(n=3000, seed=5)
    _, pi0 = core.fit_baseline(df)
    gm = core.group_metrics(df, pi0, n_boot=300, seed=5).set_index("Subgroup")
    row = gm.loc["Female (S1)"]
    print(f"  Female: sd_exact={row['sd_exact']:.2f}  "
          f"sd_boot={row['sd_boot']:.2f}  sd_across_datasets={sd_truth:.2f}")
    print(gm[["sd_exact", "sd_boot"]].round(2).to_string())

    assert abs(row["sd_boot"] - sd_truth) / sd_truth < 0.30, \
        "bootstrap SD should be within 30% of the true sampling SD"
    assert (gm["sd_boot"] < gm["sd_exact"]).mean() > 0.5, \
        "analytic SD should exceed the bootstrap SD (conservative null)"


def test_posterior_ias_matches_the_direct_computation():
    """The posterior IAS is computed in closed form from the design covariance
    matrices rather than by building the (L, n) linear predictors, which at ACS
    scale would ask for 5.2 GiB. Assert the closed form is exact, so the
    optimisation can never silently change a published number."""
    df = core.simulate_data(n=2000, scenario=3, seed=42)
    rng = np.random.default_rng(0)
    L = 300
    post = {"alpha": rng.normal(0, 0.1, L),
            "beta": rng.normal(0.5, 0.1, (L, 4)),
            "gamma": rng.normal(-0.4, 0.1, (L, 3)),
            "delta": rng.normal(-0.3, 0.1, (L, 3))}

    d2 = core._add_interactions(df)
    X = d2[["X1", "X2", "X3", "X4"]].values.astype(float)
    S = d2[["S1", "S2", "S3"]].values.astype(float)
    I = d2[["S1S2", "S1S3", "S2S3"]].values.astype(float)
    eta_M = post["alpha"][:, None] + post["beta"] @ X.T
    eta_I = post["gamma"] @ S.T + post["delta"] @ I.T
    vM, vI = eta_M.var(axis=1, ddof=1), eta_I.var(axis=1, ddof=1)
    ias_direct = vI / (vM + vI)
    cov_direct = np.array([np.cov(eta_M[l], eta_I[l], ddof=1)[0, 1]
                           for l in range(L)])

    out = core.compute_ias(df, posterior=post)
    err_ias = float(np.abs(out["ias_post"] - ias_direct).max())
    err_cov = float(np.abs(out["post_cov_term"] - cov_direct).max())
    print(f"  max |IAS closed-form - direct| = {err_ias:.2e}")
    print(f"  max |cov closed-form - direct| = {err_cov:.2e}")
    assert err_ias < 1e-10, "closed-form posterior IAS must match the direct form"
    assert err_cov < 1e-10, "closed-form covariance must match the direct form"


def test_posterior_summary_refuses_equal_tailed_intervals():
    """The manuscript reports HDIs for coefficients. Newer ArviZ defaults to
    equal-tailed intervals and names them eti<pct>_lb/_ub, so the same code on
    a newer ArviZ silently published a different kind of interval. Assert we
    get an HDI, and that an ETI is rejected loudly rather than relabelled."""
    import arviz as az
    rng = np.random.default_rng(0)
    draws = {"alpha": rng.normal(size=(4, 500)),
             "beta": rng.normal(size=(4, 500, 4)),
             "gamma": rng.normal(size=(4, 500, 3)),
             "delta": rng.normal(size=(4, 500, 3))}
    try:                                        # ArviZ >= 1.0: groups are keyed
        idata = az.from_dict({"posterior": draws})
    except Exception:                           # ArviZ 0.x: posterior is positional
        idata = az.from_dict(draws)
    cols = list(core.posterior_summary(idata).columns)
    print(f"  interval columns: {[c for c in cols if 'hdi' in c or 'eti' in c]}")
    assert any(c.startswith("hdi_95") for c in cols), \
        f"expected a 95% HDI, got {cols}"

    real = az.summary

    def eti_only(*a, **k):                      # emulate newer ArviZ
        if "ci_kind" in k or "hdi_prob" in k:
            raise TypeError("unsupported")
        df = real(*a, **{x: y for x, y in k.items() if x != "ci_prob"})
        # ArviZ 0.x returns hdi_* here; ArviZ >= 1.0 already returns eti*.
        h = [c for c in df.columns if c.startswith("hdi")]
        return df.rename(columns={h[0]: "eti95_lb", h[1]: "eti95_ub"}) if h else df

    az.summary = eti_only
    try:
        core.posterior_summary(idata)
        raised = False
    except RuntimeError:
        raised = True
    finally:
        az.summary = real
    print("  equal-tailed substitution rejected:", raised)
    assert raised, "an equal-tailed interval must not be relabelled as an HDI"


def test_equal_tailed_interval_is_labelled_and_correct():
    draws = np.random.default_rng(0).normal(size=200000)
    lo, hi = core.equal_tailed_interval(draws, 0.95)
    assert abs(lo + 1.96) < 0.05 and abs(hi - 1.96) < 0.05
    print(f"  95% equal-tailed on N(0,1): ({lo:.2f}, {hi:.2f})")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        print(f"\n{fn.__name__}")
        try:
            fn()
            print("  PASS")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
