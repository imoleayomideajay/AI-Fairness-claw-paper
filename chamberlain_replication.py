"""
chamberlain_replication.py
==========================

Monte Carlo replication study for the expected-outcome baseline framework.

The original simulation reported a single realisation per scenario at seed 42.
That is enough to illustrate the framework but not enough to characterise it:
with one draw there is no way to tell an attenuated estimate from noise, and no
way to know whether the standardised gap test is correctly calibrated.

This script runs `N_REPS` independent replications per scenario and reports:

  * bias and RMSE of the structural coefficients against their data-generating
    values, and coverage of the nominal 95% confidence intervals;
  * empirical type-I error of the standardised gap G* under Scenario 1, where
    the true gap is zero, for the analytic null and for the bootstrap;
  * power under Scenarios 2, 3 and 5;
  * the sampling distribution of the IAS in each scenario, which tells us
    whether the calibration ladder reported in the manuscript is a stable
    property or an artefact of one dataset.

Outputs -> tables_replication/*.csv, figures_wires/fig6_replication.{png,pdf}

Runtime: roughly 5-10 minutes at the default settings.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import chamberlain_core as core

SEED = 42
N_REPS = 1000          # replications per scenario
N_OBS = 3000           # sample size per replication, matching the main study
BOOT_REPS = 200        # replications used for the bootstrap calibration check
BOOT_B = 150           # bootstrap resamples within each of those replications

# Output paths are anchored to this file's own directory, so the script
# writes beside itself no matter which directory it is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLES = os.path.join(_HERE, "tables_replication")
OUT_FIGS = os.path.join(_HERE, "figures_wires")
os.makedirs(OUT_TABLES, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

COEF_NAMES = ["Female", "Minority", "Disabled",
              "Female×Minority", "Female×Disabled", "Minority×Disabled"]
COEF_IDX = {n: 5 + i for i, n in enumerate(COEF_NAMES)}   # intercept + 4 X first
SUBGROUPS = ["Female (S1)", "Minority (S2)", "Disabled (S3)",
             "Female ∩ Minority", "Female ∩ Disabled",
             "Minority ∩ Disabled", "F ∩ M ∩ D"]


# ---------------------------------------------------------------------------
def run_replications(scenario: int, n_reps: int = N_REPS, n: int = N_OBS):
    """One pass of the audit per replication; returns tidy per-rep records."""
    coef_rows, gap_rows, ias_rows = [], [], []

    for rep in range(n_reps):
        seed = SEED + 1_000_000 * scenario + rep
        df = core.simulate_data(n=n, scenario=scenario, seed=seed)

        try:
            _, pi0 = core.fit_baseline(df)
            fit, df2 = core.fit_structural(df)
        except Exception:
            continue

        params = np.asarray(fit.params, dtype=float)
        ses = np.asarray(fit.bse, dtype=float)
        crit = stats.norm.ppf(0.975)

        rec = {"scenario": scenario, "rep": rep}
        for name, j in COEF_IDX.items():
            rec[f"{name}__est"] = params[j]
            rec[f"{name}__lo"] = params[j] - crit * ses[j]
            rec[f"{name}__hi"] = params[j] + crit * ses[j]
            rec[f"{name}__p"] = float(fit.pvalues[j])
        coef_rows.append(rec)

        gm = core.group_metrics(df, pi0).set_index("Subgroup")
        g = {"scenario": scenario, "rep": rep}
        for sg in SUBGROUPS:
            g[f"{sg}__G_star"] = gm.loc[sg, "G_star"]
            g[f"{sg}__p"] = gm.loc[sg, "p_value"]
            g[f"{sg}__p_fdr"] = gm.loc[sg, "p_fdr"]
        gap_rows.append(g)

        ias = core.compute_ias(df2, params=params)
        ias_rows.append({"scenario": scenario, "rep": rep,
                         "ias": ias["ias_freq"],
                         "ias_on_total": ias["freq_ias_on_total"],
                         "cov_share": ias["freq_cov_share_of_total"]})

    return (pd.DataFrame(coef_rows), pd.DataFrame(gap_rows), pd.DataFrame(ias_rows))


def bootstrap_calibration(scenario: int = 1, n_reps: int = BOOT_REPS,
                          B: int = BOOT_B, n: int = N_OBS,
                          rep_start: int = 0) -> pd.DataFrame:
    """Type-I error of the analytic vs bootstrap G* test under no bias."""
    rows = []
    for rep in range(rep_start, rep_start + n_reps):
        seed = SEED + 7_000_000 + rep
        df = core.simulate_data(n=n, scenario=scenario, seed=seed)
        try:
            _, pi0 = core.fit_baseline(df)
            gm = core.group_metrics(df, pi0, n_boot=B, seed=seed).set_index("Subgroup")
        except Exception:
            continue
        for sg in SUBGROUPS:
            rows.append({"subgroup": sg,
                         "G_star": gm.loc[sg, "G_star"],
                         "G_star_boot": gm.loc[sg, "G_star_boot"],
                         "sd_exact": gm.loc[sg, "sd_exact"],
                         "sd_boot": gm.loc[sg, "sd_boot"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def summarise_coefficients(coefs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, block in coefs.groupby("scenario"):
        truth = core.true_structural_params(int(scenario))
        for name in COEF_NAMES:
            est = block[f"{name}__est"].values
            lo = block[f"{name}__lo"].values
            hi = block[f"{name}__hi"].values
            t = truth[name]
            # Scenario 5's minority coefficient has no closed-form target: the
            # false-negative flip contributes to it alongside gamma_2, so bias
            # and coverage are undefined rather than zero.
            defined = np.isfinite(t)
            rows.append({
                "Scenario": int(scenario),
                "Parameter": name,
                "True": round(t, 3) if defined else "n/a",
                "Mean estimate": round(float(est.mean()), 3),
                "Bias": round(float(est.mean() - t), 3) if defined else "n/a",
                "SD": round(float(est.std(ddof=1)), 3),
                "RMSE": round(float(np.sqrt(np.mean((est - t) ** 2))), 3)
                        if defined else "n/a",
                "Coverage 95%": round(float(np.mean((lo <= t) & (t <= hi))), 3)
                                if defined else "n/a",
                "Power/size at 5%": round(float(np.mean(block[f"{name}__p"] < 0.05)), 3),
            })
    return pd.DataFrame(rows)


def summarise_gaps(gaps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, block in gaps.groupby("scenario"):
        for sg in SUBGROUPS:
            gs = block[f"{sg}__G_star"].values.astype(float)
            rows.append({
                "Scenario": int(scenario),
                "Subgroup": sg,
                "Mean G*": round(float(np.nanmean(gs)), 3),
                "SD G*": round(float(np.nanstd(gs, ddof=1)), 3),
                "Reject at 5%": round(float(np.mean(block[f"{sg}__p"] < 0.05)), 3),
                "Reject at 5% (FDR)": round(float(np.mean(block[f"{sg}__p_fdr"] < 0.05)), 3),
            })
    return pd.DataFrame(rows)


def summarise_ias(ias: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, block in ias.groupby("scenario"):
        v = block["ias"].values
        rows.append({
            "Scenario": int(scenario),
            "Label": core.SCENARIO_LABELS[int(scenario)],
            "Mean IAS": round(float(v.mean()), 4),
            "SD": round(float(v.std(ddof=1)), 4),
            "2.5%": round(float(np.percentile(v, 2.5)), 4),
            "97.5%": round(float(np.percentile(v, 97.5)), 4),
            "Mean IAS on Var(eta)": round(float(block["ias_on_total"].mean()), 4),
            "Mean cov share of Var(eta)": round(float(block["cov_share"].mean()), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def make_figure(ias_summary, gap_summary, boot):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 300,
                         "savefig.bbox": "tight"})
    EXP, IDENT, NEU = "#4b6b8a", "#8c3b52", "#8a8f98"

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))

    # (a) IAS sampling distribution per scenario
    ax = axes[0]
    xs = ias_summary["Scenario"].values
    ax.errorbar(xs, ias_summary["Mean IAS"],
                yerr=[ias_summary["Mean IAS"] - ias_summary["2.5%"],
                      ias_summary["97.5%"] - ias_summary["Mean IAS"]],
                fmt="o", color=EXP, capsize=3, lw=1.3, markersize=5)
    ax.set_xticks(xs)
    ax.set_xticklabels([core.SCENARIO_LABELS[s] for s in xs],
                       rotation=25, ha="right", fontsize=7.4)
    ax.set_ylabel("Inequality Attribution Score")
    ax.set_title("(a) IAS across replications", loc="left", fontsize=9)

    # (b) type-I error / power of G* for the F∩M intersection
    ax = axes[1]
    sub = gap_summary[gap_summary["Subgroup"] == "Female ∩ Minority"]
    ax.bar(sub["Scenario"], sub["Reject at 5%"], width=0.55, color=EXP, alpha=0.45,
           label="unadjusted")
    ax.bar(sub["Scenario"], sub["Reject at 5% (FDR)"], width=0.28, color=IDENT,
           label="FDR-adjusted")
    ax.axhline(0.05, color=NEU, ls="--", lw=0.9)
    ax.text(0.62, 0.11, "nominal 5%", fontsize=6.8, color=NEU, ha="left")
    ax.set_xticks(sub["Scenario"])
    ax.set_xticklabels([core.SCENARIO_LABELS[s] for s in sub["Scenario"]],
                       rotation=25, ha="right", fontsize=7.4)
    ax.set_ylabel("Rejection rate, F ∩ M", fontsize=8.4)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7)
    ax.set_title("(b) Size and power of $G^{*}$", loc="left", fontsize=9)

    # (c) analytic vs bootstrap null calibration
    ax = axes[2]
    g = boot["G_star"].dropna().values
    gb = boot["G_star_boot"].dropna().values
    bins = np.linspace(-4, 4, 45)
    ax.hist(g, bins=bins, density=True, color=EXP, alpha=0.55, label="analytic")
    ax.hist(gb, bins=bins, density=True, histtype="step", lw=1.4,
            color=IDENT, label="bootstrap")
    xs = np.linspace(-4, 4, 300)
    ax.plot(xs, stats.norm.pdf(xs), color="#2f3b45", lw=1.1, ls="--",
            label="N(0,1)")
    ax.set_xlabel("$G^{*}$ under no bias")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7)
    ax.set_title("(c) Null calibration", loc="left", fontsize=9)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_FIGS, f"fig6_replication.{ext}"))
    plt.close(fig)


# ---------------------------------------------------------------------------
RAW = os.path.join(OUT_TABLES, "_raw")


def run_one(scenario: int) -> None:
    """Run and cache a single scenario. Lets the study be executed in chunks."""
    os.makedirs(RAW, exist_ok=True)
    t = time.time()
    c, g, i = run_replications(scenario)
    c.to_csv(f"{RAW}/coefs_s{scenario}.csv", index=False)
    g.to_csv(f"{RAW}/gaps_s{scenario}.csv", index=False)
    i.to_csv(f"{RAW}/ias_s{scenario}.csv", index=False)
    print(f"  scenario {scenario} ({core.SCENARIO_LABELS[scenario]:14}) "
          f"{len(c):4} reps in {time.time()-t:5.1f}s")


def run_bootstrap(chunk: int | None = None, n_chunks: int = 4) -> None:
    """Bootstrap calibration, optionally one chunk at a time.

    The calibration is the slowest part of the study (BOOT_REPS x BOOT_B
    logistic fits), so it can be split across separate invocations and
    reassembled.
    """
    os.makedirs(RAW, exist_ok=True)
    t = time.time()
    if chunk is None:
        bootstrap_calibration().to_csv(f"{RAW}/bootstrap.csv", index=False)
    else:
        per = BOOT_REPS // n_chunks
        df = bootstrap_calibration(n_reps=per, rep_start=chunk * per)
        df.to_csv(f"{RAW}/bootstrap_chunk{chunk}.csv", index=False)
        parts = [f"{RAW}/bootstrap_chunk{c}.csv" for c in range(n_chunks)]
        if all(os.path.exists(p) for p in parts):
            pd.concat([pd.read_csv(p) for p in parts],
                      ignore_index=True).to_csv(f"{RAW}/bootstrap.csv", index=False)
            print("  all chunks present -> bootstrap.csv assembled")
    print(f"  bootstrap calibration in {time.time()-t:.1f}s")


def main():
    t0 = time.time()
    print(f"Monte Carlo replication study: {N_REPS} reps x 5 scenarios, "
          f"n = {N_OBS}, seed base {SEED}")

    missing = [sc for sc in (1, 2, 3, 4, 5)
               if not os.path.exists(f"{RAW}/coefs_s{sc}.csv")]
    for sc in missing:
        run_one(sc)
    if not os.path.exists(f"{RAW}/bootstrap.csv"):
        run_bootstrap()

    coefs = pd.concat([pd.read_csv(f"{RAW}/coefs_s{sc}.csv") for sc in (1, 2, 3, 4, 5)],
                      ignore_index=True)
    gaps = pd.concat([pd.read_csv(f"{RAW}/gaps_s{sc}.csv") for sc in (1, 2, 3, 4, 5)],
                     ignore_index=True)
    ias = pd.concat([pd.read_csv(f"{RAW}/ias_s{sc}.csv") for sc in (1, 2, 3, 4, 5)],
                    ignore_index=True)

    coef_summary = summarise_coefficients(coefs)
    gap_summary = summarise_gaps(gaps)
    ias_summary = summarise_ias(ias)

    boot = pd.read_csv(f"{RAW}/bootstrap.csv")

    boot_summary = (boot.groupby("subgroup")
                    .agg(mean_G_star=("G_star", "mean"),
                         sd_G_star=("G_star", lambda s: s.std(ddof=1)),
                         mean_G_star_boot=("G_star_boot", "mean"),
                         sd_G_star_boot=("G_star_boot", lambda s: s.std(ddof=1)),
                         typeI_analytic=("G_star", lambda s: float(np.mean(np.abs(s) > 1.96))),
                         typeI_boot=("G_star_boot", lambda s: float(np.mean(np.abs(s) > 1.96))),
                         mean_sd_ratio=("sd_boot", "mean"))
                    .round(4).reset_index())
    boot_summary["mean_sd_ratio"] = (
        boot.groupby("subgroup").apply(
            lambda d: float((d["sd_boot"] / d["sd_exact"]).mean()),
            include_groups=False).round(4).values)

    coef_summary.to_csv(f"{OUT_TABLES}/rep_table1_coefficients.csv", index=False)
    gap_summary.to_csv(f"{OUT_TABLES}/rep_table2_gap_tests.csv", index=False)
    ias_summary.to_csv(f"{OUT_TABLES}/rep_table3_ias.csv", index=False)
    boot_summary.to_csv(f"{OUT_TABLES}/rep_table4_null_calibration.csv", index=False)
    coefs.to_csv(f"{OUT_TABLES}/rep_raw_coefficients.csv", index=False)

    make_figure(ias_summary, gap_summary, boot)

    print("\n=== Coefficient recovery, Scenario 3 ===")
    print(coef_summary[coef_summary.Scenario == 3].to_string(index=False))
    print("\n=== IAS sampling distribution ===")
    print(ias_summary.to_string(index=False))
    print("\n=== Null calibration of G* (Scenario 1) ===")
    print(boot_summary.to_string(index=False))
    print(f"\nTotal runtime {time.time()-t0:.1f}s -> {OUT_TABLES}/")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", type=int, choices=[1, 2, 3, 4, 5, 6],
                    help="run and cache a single scenario, then exit. The "
                         "default run covers scenarios 1-5; scenario 6 is "
                         "available on request.")
    ap.add_argument("--bootstrap", action="store_true",
                    help="run and cache the bootstrap calibration, then exit")
    ap.add_argument("--boot-chunk", type=int,
                    help="run one quarter of the bootstrap calibration (0-3)")
    args = ap.parse_args()

    if args.scenario:
        run_one(args.scenario)
    elif args.boot_chunk is not None:
        run_bootstrap(chunk=args.boot_chunk)
    elif args.bootstrap:
        run_bootstrap()
    else:
        main()
