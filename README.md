# Chamberlain Fairness Framework
## Reproducing "Extending Chamberlain's Law for AI Fairness"

---

## Repository Structure

```
chamberlain_fairness/
├── main.tex                    # LaTeX manuscript (Overleaf-ready)
├── refs.bib                    # BibTeX references
├── chamberlain_fairness.py     # Full Python analysis script
├── README.md                   # This file
├── figures/                    # Generated figures (PDF + PNG)
│   ├── fig1_forest_plot.*
│   ├── fig2_obs_exp.*
│   ├── fig3_union_gaps.*
│   ├── fig4_ias.*
│   └── fig5_scenario_comparison.*
└── tables/                     # Generated tables (CSV)
    ├── table1_summary.csv
    ├── table2_obs_exp.csv
    ├── table3_frequentist.csv
    ├── table4_bayesian.csv
    ├── table5_ias.csv
    └── table6_union.csv
```

---

## Requirements

Python ≥ 3.10 is recommended. Install all dependencies via pip:

```bash
pip install numpy pandas scipy statsmodels scikit-learn \
            matplotlib seaborn pymc arviz
```

Or use conda:

```bash
conda create -n chamberlain python=3.11
conda activate chamberlain
conda install -c conda-forge pymc arviz statsmodels scikit-learn seaborn
```

Tested with:
- numpy 1.26, pandas 2.1, scipy 1.11
- statsmodels 0.14, scikit-learn 1.3
- pymc 5.9, arviz 0.17
- matplotlib 3.8, seaborn 0.13

---

## Running the Code

From the repository root, run:

```bash
python chamberlain_fairness.py
```

This will:
1. Simulate datasets for all five bias scenarios (n = 3,000 each).
2. Fit the Chamberlain baseline logistic regression model.
3. Compute observed vs. expected group fairness metrics.
4. Fit the frequentist structural logistic regression model.
5. Fit the Bayesian logistic regression model (4 chains × 2,000 draws;
   expect ~5–15 minutes depending on your CPU).
6. Compute the Inequality Attribution Score (IAS) for all scenarios.
7. Compute inclusion–exclusion union-level fairness metrics.
8. Save all five figures to `./figures/`.
9. Save all six tables to `./tables/`.
10. Print a summary of main findings to the console.

**Note on runtime:** The Bayesian fitting step is the most time-consuming.
For a quick test run, reduce `n_draws` and `n_tune` in the `fit_bayesian_model`
calls inside `main()` (e.g., to 500 each). Convergence diagnostics (R-hat)
may not pass the < 1.01 threshold with fewer draws.

---

## Compiling the LaTeX Manuscript

The manuscript uses standard LaTeX packages available in any full TeX
distribution (e.g., TeX Live, MiKTeX, or Overleaf).

### Overleaf
1. Create a new project in Overleaf.
2. Upload `main.tex` and `refs.bib`.
3. Upload the generated figures from `./figures/` (PDF versions).
4. Compile with pdfLaTeX (or XeLaTeX).

### Local compilation (pdflatex)
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The `\includegraphics` commands in the LaTeX source reference files in a
`figures/` subdirectory relative to `main.tex`. Ensure the figure files
are in that location before compiling.

---

## Reproducing Specific Paper Elements

| Paper element                     | Python function               | Output file                    |
|-----------------------------------|-------------------------------|--------------------------------|
| Table 1 – Dataset summary         | `export_tables()`             | `tables/table1_summary.csv`    |
| Table 2 – Obs vs expected         | `compute_group_fairness_metrics()` | `tables/table2_obs_exp.csv` |
| Table 3 – Frequentist model       | `summarise_frequentist()`     | `tables/table3_frequentist.csv`|
| Table 4 – Bayesian posterior      | `summarise_bayesian()`        | `tables/table4_bayesian.csv`   |
| Table 5 – IAS                     | `compute_ias()`               | `tables/table5_ias.csv`        |
| Table 6 – Union metrics           | `compute_union_metrics_pie()` | `tables/table6_union.csv`      |
| Figure 1 – Forest plot            | `generate_figures()`          | `figures/fig1_forest_plot.*`   |
| Figure 2 – Obs vs Exp bar chart   | `generate_figures()`          | `figures/fig2_obs_exp.*`       |
| Figure 3 – Union gaps             | `generate_figures()`          | `figures/fig3_union_gaps.*`    |
| Figure 4 – IAS plot               | `generate_figures()`          | `figures/fig4_ias.*`           |
| Figure 5 – Scenario comparison    | `generate_figures()`          | `figures/fig5_scenario_comparison.*` |

---

## Key Design Decisions and Assumptions

1. **Scenario 3 is the primary analysis.** The manuscript reports numerical
   results from Scenario 3 (intersectional bias). Results in Tables 2–4 and
   Figures 1–3 correspond to Scenario 3.

2. **Random seed.** All results are reproducible using `SEED = 42`. Changing
   the seed will produce slightly different simulated values but the same
   qualitative findings.

3. **Legitimate predictors.** X1–X4 (education, experience, test score,
   interview score) are designated as legitimate. Their mild correlations
   with protected attributes are intentional and reflect realistic structural
   disadvantage in feature acquisition.

4. **Bayesian priors.** Weakly informative Normal(0, 1) priors are used for
   all coefficients and Normal(0, 0.5) for interaction terms, following
   Gelman et al. (2008). Prior sensitivity analysis (Appendix C) shows
   results are not materially sensitive to reasonable prior variations.

5. **IAS interpretation.** IAS = 0 in Scenario 1 by construction, as there
   are no identity terms in the data-generating process. In Scenario 4
   (proxy bias), IAS is near zero because bias enters through correlated
   legitimate predictors rather than direct identity terms—a deliberate
   design feature illustrating the limits and intended interpretation of IAS.

---

## Summary of Main Findings

| Finding                                              | Key metric                          |
|------------------------------------------------------|-------------------------------------|
| Marginal gaps mask intersectional disadvantage       | G(F∩M) = −66 vs G(F) = −49, G(M) = −51 |
| Intersectional bias doubles IAS vs marginal-only     | IAS(S3) = 0.31 vs IAS(S2) = 0.14   |
| Proxy bias produces near-zero IAS                    | IAS(S4) = 0.04                      |
| IE correction matters for aggregate union gaps       | Overcounts by 76 without correction |
| Bayesian credible intervals confirm F×M interaction  | P(δ₁₂ < 0 | data) = 0.999          |

---

## Citation

If you use this framework or code, please cite:

```
[Imoleayomide Ajayi, Nira Chamberlain] (2026). Extending Chamberlain's Law for AI Fairness:
A Probabilistic Framework for Quantifying Structural Disparities in
Algorithmic Decision-Making. [Journal Name].
```

---

## Licence

Code released under MIT Licence. See `LICENSE` (not included here; add as needed).
