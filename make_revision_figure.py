"""
Figure for the revision: what each method concludes about a decision rule that
is unbiased by construction.

Left  — the estimated minority gap under Scenario 6, where the truth is zero.
Right — how often each method flags disparity across 300 bias-free datasets.

Outputs -> figures_wires/fig7_method_comparison.{png,pdf}
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures_wires"
OUT.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#4a4a4a", "xtick.color": "#4a4a4a",
    "ytick.color": "#4a4a4a", "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

INK = "#1f2933"
ROSE = "#8c3b52"
TEAL = "#3f7d6e"
NEUTRAL = "#8a8f98"


def main():
    fp = pd.read_csv(ROOT / "tables_revision/R2_false_positive_rates.csv")
    r1 = pd.read_csv(ROOT / "tables_revision/R1_confounded_comparison.csv")
    minority = r1.set_index("Protected group").loc["Minority"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.6),
                                  gridspec_kw={"width_ratios": [1, 1.25]})

    # ---- (a) point estimates against a known truth of zero ----------------
    labels = ["Statistical\nparity", "Propensity\nscore matching",
              "Expected-outcome\nbaseline"]
    vals = [float(minority["Statistical parity diff"]),
            float(minority["PSM ATT"]),
            float(minority["Expected-outcome Δ"])]
    cols = [ROSE, NEUTRAL, TEAL]
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=cols, height=0.55)
    ax.axvline(0, color=INK, lw=1.2)
    for yi, v in zip(y, vals):
        ax.text(v - 0.006 if v < 0 else v + 0.006, yi, f"{v:+.3f}",
                va="center", ha="right" if v < 0 else "left",
                fontsize=8.5, fontweight="bold",
                color=ROSE if abs(v) > 0.05 else INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(-0.135, 0.045)
    ax.set_xlabel("Estimated minority gap")
    ax.set_title("(a) A system with no bias at all", loc="left", fontsize=9.5)
    ax.text(0.004, 2.42, "truth = 0", fontsize=8, color=INK, style="italic")

    # ---- (b) false-positive rates -----------------------------------------
    order = ["Four-fifths rule", "Statistical parity |diff|>0.05",
             "PSM p<0.05", "LRT p<0.05", "Expected-outcome G* FDR p<0.05"]
    pretty = {"Four-fifths rule": "Four-fifths rule\n(EEOC standard)",
              "Statistical parity |diff|>0.05": "Statistical parity",
              "PSM p<0.05": "Propensity score\nmatching",
              "LRT p<0.05": "Likelihood ratio\ntest",
              "Expected-outcome G* FDR p<0.05": "Expected-outcome\nbaseline"}
    f = fp.set_index("Method").loc[order, "Flags disparity (%)"]
    cols2 = [ROSE, ROSE, NEUTRAL, TEAL, TEAL]
    y2 = np.arange(len(order))[::-1]
    ax2.barh(y2, f.values, color=cols2, height=0.58)
    ax2.axvline(5, color=NEUTRAL, ls="--", lw=1.0)
    ax2.text(7.5, 4.35, "nominal 5%", fontsize=7.6, color=NEUTRAL)
    for yi, v in zip(y2, f.values):
        ax2.text(v + 1.4, yi, f"{v:.1f}%", va="center", fontsize=8.5,
                 fontweight="bold", color=INK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([pretty[o] for o in order], fontsize=8.5)
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Datasets flagged as showing disparity (%)")
    ax2.set_title("(b) Across 300 bias-free datasets", loc="left", fontsize=9.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig7_method_comparison.{ext}")
    plt.close(fig)
    print("wrote fig7_method_comparison.png / .pdf")


if __name__ == "__main__":
    main()
