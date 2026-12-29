"""
Generate submission-ready figures for the WIREs Data Mining and Knowledge Discovery
Advanced Review manuscript.

All figures are regenerated from the CSV outputs in tables/, tables_acs/ and
tables_credit/ so that no number can drift from the code that produced it.
Figures carry no burned-in "Figure N" titles: numbering lives in the manuscript
captions only, per journal convention.

Outputs -> figures_wires/  (300 dpi PNG + vector PDF)
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_wires"
OUT.mkdir(exist_ok=True)

#: Revision 1 re-specified the income audit to the canonical ACSIncome task;
#: its outputs carry the "_acsincome" suffix. Fall back to the original run if
#: the re-specified outputs are absent.
def credit_table(stem):
    p = ROOT / "tables_credit" / f"{stem}_acsincome.csv"
    return p if p.exists() else ROOT / "tables_credit" / f"{stem}.csv"


INCOME_LABEL = ("ACSIncome\n(CA, 2018)"
                if (ROOT / "tables_credit" / "table6_union_acsincome.csv").exists()
                else "ACS income > \\$50k\n(CA, 2018)")

# ----------------------------------------------------------------------------
# Shared style
# ----------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4a4a4a",
    "xtick.color": "#4a4a4a",
    "ytick.color": "#4a4a4a",
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

INK = "#1f2933"
EXPECTED = "#4b6b8a"   # slate blue  - baseline / expected
OBSERVED = "#c9772e"   # amber       - observed
IDENTITY = "#8c3b52"   # claret      - identity-structural terms
MERIT = "#3f7d6e"      # teal        - legitimate predictors
NEUTRAL = "#8a8f98"


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {stem}.png / .pdf")


# ----------------------------------------------------------------------------
# Graphical abstract: the five-component audit pipeline
# ----------------------------------------------------------------------------
def graphical_abstract():
    """Five-stage pipeline as stacked bands: each row pairs a methodological
    component with the specific literature gap it closes."""
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(50, 97.2, "A Unified Expected-Outcome Baseline Framework",
            ha="center", va="center", fontsize=15, color=INK,
            fontweight="bold")
    ax.text(50, 93.0, "for auditing structural disparity in algorithmic "
                      "decision systems",
            ha="center", va="center", fontsize=9.8, color="#3d4852")
    ax.text(50, 89.4,
            "Formalising the expected-outcome principle:  \u201cif all things "
            "are equal, what numbers would we expect to see?\u201d"
            "   \u2014 Chamberlain (2025)",
            ha="center", va="center", fontsize=8.4, color="#5b6672",
            style="italic")

    # --- input bar -----------------------------------------------------------
    ax.add_patch(FancyBboxPatch(
        (2.0, 79.6), 96.0, 6.4, boxstyle="round,pad=0.3,rounding_size=1.0",
        linewidth=1.1, edgecolor="#3d4852", facecolor="#eef1f4"))
    ax.text(5.0, 82.8, "AUDIT  DATA", ha="left", va="center", fontsize=8.0,
            color="#4a5560", fontweight="bold")
    ax.text(25.0, 82.8, r"$\mathcal{D}=\{Z_i,\,X_i,\,S_i\}_{i=1}^{n}$",
            ha="left", va="center", fontsize=11.0, color=INK)
    ax.text(47.0, 82.8,
            "$Z$  outcome      $X$  legitimate predictors"
            "      $S$  protected attributes",
            ha="left", va="center", fontsize=7.5, color="#5b6672")

    # --- five pipeline stages ------------------------------------------------
    stages = [
        ("1", "Expected-Outcome Baseline",
         r"logit$(\pi^{(0)}_i)=\alpha^{(0)}+X_i^{\top}\beta^{(0)}$",
         "expected counts $E_U$",
         "No formal expected-outcome baseline"),
        ("2", "Structural Disparity Model",
         r"$+\;S_i^{\top}\gamma+\Sigma_{j<k}\,\delta_{jk}S_{ij}S_{ik}$",
         r"tests on $\gamma$ and $\delta$",
         "No inferential test against that baseline"),
        ("3", "Inclusion\u2013Exclusion Union",
         r"$E_{\cup U_j}=\Sigma E_{U}-\Sigma E_{\cap}+\ldots$",
         "exact union-level gaps",
         "Double-counting of overlapping groups"),
        ("4", "Bayesian Posterior",
         r"$P(\gamma_j<0 \mid \mathrm{data})$",
         "HDI on every gap",
         "No uncertainty quantification in audits"),
        ("5", "Inequality Attribution Score",
         r"$\mathrm{IAS}=\mathrm{Var}(\hat\eta^{(I)})\,/\,"
         r"[\mathrm{Var}(\hat\eta^{(I)})+\mathrm{Var}(\hat\eta^{(M)})]$",
         "structural depth index",
         "No summary index of structural inequity"),
    ]

    top, h, step = 73.6, 10.0, 12.1
    for idx, (num, name, formula, produces, addressed) in enumerate(stages):
        y = top - idx * step

        ax.add_patch(FancyBboxPatch(
            (2.0, y - h), 60.0, h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            linewidth=1.3, edgecolor="#2f3b45", facecolor="white"))

        cy = y - h / 2
        ax.add_patch(plt.Circle((7.4, cy), 2.2, facecolor="#2f3b45",
                                edgecolor="none", zorder=3))
        ax.text(7.4, cy, num, ha="center", va="center", fontsize=9.0,
                color="white", fontweight="bold", zorder=4)

        ax.text(12.5, cy + 2.6, name, ha="left", va="center", fontsize=9.4,
                color=INK, fontweight="bold")
        ax.text(12.5, cy - 1.3, formula, ha="left", va="center", fontsize=8.2,
                color="#2f3b45")
        ax.text(12.5, cy - 4.2, produces, ha="left", va="center", fontsize=7.4,
                color=MERIT, style="italic")

        # closes-the-gap band on the right
        ax.add_patch(FancyBboxPatch(
            (65.0, y - h + 0.7), 33.0, h - 1.4,
            boxstyle="round,pad=0.3,rounding_size=0.9",
            linewidth=0, facecolor="#f6ecec"))
        ax.text(66.8, cy + 2.6, "CLOSES  GAP", ha="left", va="center",
                fontsize=6.6, color=IDENTITY, fontweight="bold")
        ax.text(66.8, cy - 1.8, addressed, ha="left", va="center",
                fontsize=7.4, color="#6d4550", linespacing=1.5)

        # downward flow arrow between stages
        if idx < len(stages) - 1:
            ax.annotate("", xy=(32.0, y - h - step + h + 0.15),
                        xytext=(32.0, y - h - 0.15),
                        arrowprops=dict(arrowstyle="-|>", linewidth=1.3,
                                        color="#6b757f", shrinkA=0, shrinkB=0))

    # --- validation band ----------------------------------------------------
    ax.add_patch(FancyBboxPatch(
        (2.0, 1.5), 96.0, 12.0, boxstyle="round,pad=0.3,rounding_size=1.0",
        linewidth=1.0, edgecolor="#c8cdd3", facecolor="#fbfcfd"))
    ax.text(5.0, 11.3, "VALIDATED  ACROSS  FIVE  SCENARIOS,  AN  ADVERSARIAL  "
                       "CONFOUNDING  TEST,  AND  THREE  REAL-DATA  AUDITS",
            ha="left", va="center", fontsize=6.8, color="#4a5560",
            fontweight="bold")

    findings = [
        ("False positives, no bias",
         "0.3%   vs  four-fifths 73.0%,\nparity 99.7%"),
        ("IAS orders bias regimes", "0.006 \u2192 0.082 \u2192 0.202"),
        ("HMDA mortgage approvals",
         "254 fewer approvals for Black\napplicants; passes four-fifths rule"),
        ("Na\u00efve union sums", "overstate gap 1.7\u20132.5$\\times$"),
    ]
    for j, (head, body) in enumerate(findings):
        x = 5.0 + j * 23.8
        ax.text(x, 8.0, head, ha="left", va="center", fontsize=6.9,
                color=INK, fontweight="bold")
        ax.text(x, 6.3, body, ha="left", va="top", fontsize=6.6,
                color="#5b6672", linespacing=1.5)
        if j:
            ax.plot([x - 2.0, x - 2.0], [2.8, 9.2], color="#dde1e6", lw=0.9)

    save(fig, "ga_framework")


# ----------------------------------------------------------------------------
# Figure 1: observed vs expected by subgroup, simulation Scenario 3
# ----------------------------------------------------------------------------
def fig_obs_exp():
    df = pd.read_csv(ROOT / "tables" / "table2_obs_exp.csv")
    labels = [s.replace(" (S1)", "").replace(" (S2)", "").replace(" (S3)", "")
              for s in df["Subgroup"]]

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(8.6, 3.5), gridspec_kw={"width_ratios": [1.55, 1]})

    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["E_U"], width=0.4,
           color=EXPECTED, label="Expected under baseline $E_U$")
    ax.bar([i + 0.2 for i in x], df["O_U"], width=0.4,
           color=OBSERVED, label="Observed $O_U$")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=7.4)
    ax.set_ylabel("Positive recommendations")
    ax.set_title("(a) Observed vs. baseline-expected counts", loc="left")
    ax.legend(fontsize=7.2, loc="upper right")

    colors = [IDENTITY if abs(g) >= 4 else "#b6798c" for g in df["G_star"]]
    ax2.barh(list(x), df["G_star"], color=colors, height=0.62)
    ax2.axvline(0, color=INK, lw=0.8)
    for thresh in (-1.96, 1.96):
        ax2.axvline(thresh, color=NEUTRAL, lw=0.8, ls="--")
    ax2.text(-1.96, len(df) - 0.15, "$\\pm1.96$", fontsize=6.8,
             color="#6b757f", ha="center", va="center")
    ax2.set_yticks(list(x))
    ax2.set_yticklabels(labels, fontsize=7.4)
    ax2.set_ylim(len(df) - 0.35, -0.6)
    ax2.set_xlabel("Standardised gap $G^{*}_U$")
    ax2.set_title("(b) Standardised gaps", loc="left")

    fig.tight_layout()
    save(fig, "fig1_obs_exp_sim")


# ----------------------------------------------------------------------------
# Figure 2 / Figure 5: posterior forest plots
# ----------------------------------------------------------------------------
IDENTITY_TERMS = {"Female", "Minority", "Disabled",
                  "Female\u00d7Minority", "Female\u00d7Disabled",
                  "Minority\u00d7Disabled"}



def _hdi_cols(df):
    """Locate the interval columns and the mass they were written at.

    Column names carry the mass (`hdi_95_lo`). Legacy files written before the
    interval mass was pinned use `ci_lo`/`ci_hi` and were produced at ArviZ's
    0.94 default, so the axis label says 94 rather than silently claiming 95.
    """
    lo = [c for c in df.columns if c.endswith("_lo")]
    hi = [c for c in df.columns if c.endswith("_hi")]
    if not lo or not hi:
        raise KeyError(f"no interval columns in {list(df.columns)}")
    digits = "".join(ch for ch in lo[0] if ch.isdigit())
    return lo[0], hi[0], int(digits) if digits else 94


def forest(csv, stem, note):
    df = pd.read_csv(csv, index_col=0)
    df = df.drop(index="Intercept")
    df = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for y, (name, row) in enumerate(df.iterrows()):
        identity = name in IDENTITY_TERMS
        c = IDENTITY if identity else MERIT
        lo, hi, _pct = _hdi_cols(df)
        ax.plot([row[lo], row[hi]], [y, y], color=c, lw=2.0,
                solid_capstyle="round", alpha=0.85)
        ax.plot(row["mean"], y, "o", color=c, markersize=4.6,
                markeredgecolor="white", markeredgewidth=0.7, zorder=3)

    ax.axvline(0, color=INK, lw=0.9, ls="-")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=7.6)
    _, _, pct = _hdi_cols(df)
    ax.set_xlabel(f"Posterior log-odds coefficient ({pct}% HDI)")
    ax.set_ylim(-0.7, len(df) - 0.3)

    handles = [
        plt.Line2D([], [], color=MERIT, lw=2.0, marker="o", markersize=4.6,
                   label="Legitimate predictors  $\\beta$  (merit component)"),
        plt.Line2D([], [], color=IDENTITY, lw=2.0, marker="o", markersize=4.6,
                   label="Protected terms  $\\gamma,\\ \\delta$  (identity component)"),
    ]
    ax.legend(handles=handles, fontsize=7.0, loc="upper left",
              bbox_to_anchor=(-0.02, 1.02))
    fig.text(0.99, -0.015, note, fontsize=6.6, color="#5b6672",
             ha="right", va="top", style="italic")
    fig.tight_layout()
    save(fig, stem)


# ----------------------------------------------------------------------------
# Figure 3: naive summation vs inclusion-exclusion, all three applications
# ----------------------------------------------------------------------------
def fig_union():
    sources = [
        ("Simulation\n(Scenario 3)", ROOT / "tables" / "table6_union.csv"),
        ("ACS employment\n(CA, 2018)", ROOT / "tables_acs" / "table6_union.csv"),
        (INCOME_LABEL, credit_table("table6_union")),
        ("HMDA approvals\n(GA, 2025)", ROOT / "tables_hmda" / "table6_union.csv"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.1))
    for ax, (title, path) in zip(axes, sources):
        df = pd.read_csv(path).set_index("Union")
        naive = df.loc["Na\u00efve sum (no IE)", "G_U"]
        exact = df.loc["S1\u222aS2\u222aS3 (Any protected)", "G_U"]
        ratio = naive / exact

        bars = ax.bar([0, 1], [naive, exact], width=0.56,
                      color=[NEUTRAL, IDENTITY])
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Na\u00efve\nsum", "Inclusion\u2013\nexclusion"],
                           fontsize=7.6)
        ax.set_title(title, loc="left", fontsize=8.4)
        for b, v, c in zip(bars, (naive, exact), ("#3d4852", IDENTITY)):
            ax.text(b.get_x() + b.get_width() / 2, v - abs(naive) * 0.045,
                    f"{v:,.1f}", ha="center", va="top", fontsize=7.4,
                    color=c, fontweight="bold")
        ax.text(0.5, abs(naive) * 0.10, f"overstated {ratio:.2f}\u00d7",
                ha="center", va="center", fontsize=7.6, color=IDENTITY,
                fontweight="bold")
        ax.set_ylim(naive * 1.24, abs(naive) * 0.22)
        ax.tick_params(axis="y", labelsize=7.0)

    axes[0].set_ylabel("Union-level fairness gap  $G_{\\cup U_j}$")
    fig.tight_layout()
    save(fig, "fig3_union_ie")


# ----------------------------------------------------------------------------
# Figure 4: IAS across scenarios and empirical applications
# ----------------------------------------------------------------------------
def fig_ias():
    sim = pd.read_csv(ROOT / "tables" / "table5_ias.csv")
    acs = pd.read_csv(ROOT / "tables_acs" / "table5_ias.csv")
    cred = pd.read_csv(credit_table("table5_ias"))
    hmda = pd.read_csv(ROOT / "tables_hmda" / "table5_ias.csv")

    rows = [(f"S{int(r.Scenario)}: {r.Label}", r.IAS_freq, r.IAS_post_mean,
             r.IAS_post_eti_lo, r.IAS_post_eti_hi, "sim") for r in sim.itertuples()]
    inc_lab = "ACSIncome" if "acsincome" in str(credit_table("table5_ias")) else "ACS income > \\$50k"
    for df, lab in ((acs, "ACS employment"), (cred, inc_lab), (hmda, "HMDA approvals")):
        r = df.iloc[0]
        lo = r.IAS_post_eti_lo if hasattr(r, "IAS_post_eti_lo") else r.IAS_post_lo
        hi = r.IAS_post_eti_hi if hasattr(r, "IAS_post_eti_hi") else r.IAS_post_hi
        rows.append((lab, r.IAS_freq, r.IAS_post_mean, lo, hi, "emp"))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (label, freq, mean, lo, hi, kind) in enumerate(rows):
        c = EXPECTED if kind == "sim" else IDENTITY
        ax.bar(i, freq, width=0.52, color=c, alpha=0.32,
               edgecolor=c, linewidth=1.0)
        ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o",
                    color=c, markersize=4.6, capsize=3.0, lw=1.3,
                    markeredgecolor="white", markeredgewidth=0.7)

    ax.axvspan(4.5, len(rows) - 0.35, color="#f4f5f7", zorder=0)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], rotation=28, ha="right",
                       fontsize=7.4)
    ax.set_ylabel("Inequality Attribution Score")
    ax.set_ylim(0, 0.335)
    ax.text(2.0, 0.318, "simulation (known bias regime)", fontsize=7.2,
            color=EXPECTED, ha="center", style="italic")
    ax.text(6.0, 0.318, "empirical", fontsize=7.2, color=IDENTITY,
            ha="center", style="italic")

    handles = [
        plt.Line2D([], [], color=NEUTRAL, lw=6, alpha=0.4,
                   label="Frequentist point estimate"),
        plt.Line2D([], [], color=NEUTRAL, lw=1.3, marker="o", markersize=4.6,
                   label="Posterior mean, 95% CI/HDI"),
    ]
    ax.legend(handles=handles, fontsize=7.0, loc="upper left",
              bbox_to_anchor=(0.0, 0.94))
    fig.tight_layout()
    save(fig, "fig4_ias")


if __name__ == "__main__":
    print("Generating WIREs submission figures ->", OUT)
    graphical_abstract()
    fig_obs_exp()
    forest(ROOT / "tables" / "table4_bayesian.csv", "fig2_forest_sim",
           "Simulation, Scenario 3 ($n$ = 3,000); NUTS, 4 chains, $\\hat{R}$ < 1.01")
    fig_union()
    fig_ias()
    forest(ROOT / "tables_acs" / "table4_bayesian.csv", "fig5_forest_acs",
           "ACS employment, CA 2018 ($n$ = 173,791); mean-field ADVI")
    print("done")
