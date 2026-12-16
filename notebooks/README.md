# Notebooks

Pluto notebooks and headless scripts for the analyses and figures in the paper.
Fits are produced by the scripts; diagnostics, statistics and figure panels run
in Pluto.

The one exception is the light on / light off experiment, which is a Python
Jupyter notebook with its own setup: see
[§7](#7-light-on--light-off-notebook-python).

## 1. Install Julia

Developed against **Julia 1.11.7**; any 1.11.x should work. Install with
[`juliaup`](https://github.com/JuliaLang/juliaup):

```bash
# macOS / Linux
curl -fsSL https://install.julialang.org | sh

# Windows (PowerShell)
winget install julia -s msstore
```

Then:

```bash
juliaup add 1.11
juliaup default 1.11
```

## 2. Install Pluto

Pluto is a dependency of this folder's `Project.toml`, so instantiating the
environment (next section) installs it. Or add it globally:

```julia
using Pkg
Pkg.add("Pluto")
```

## 3. Set up the environment

From the **repository root**:

```bash
julia --project=notebooks -e 'using Pkg; Pkg.instantiate()'
```

`Manifest.toml` is not committed and `Project.toml` has no `[compat]` bounds,
so you get current releases, possibly newer than the paper's. The first run
takes several minutes.

`Project.toml` has two path dependencies:

- `BehaviorModels`, the package at the root of this repository (resolves
  automatically via the `[sources]` table).
- `DriftDiffusionModels`, expected at `../../DriftDiffusionModels.jl`, i.e.
  next to this repository. Clone
  [DriftDiffusionModels.jl](https://github.com/depasquale-lab/DriftDiffusionModels.jl)
  there, or edit the `[sources]` path.

## 4. Launch a Pluto notebook

From the repo root:

```bash
julia --project=notebooks -e 'using Pluto; Pluto.run()'
```

Open any `.jl` under `notebooks/` from the file picker, or directly:

```bash
julia --project=notebooks -e 'using Pluto; Pluto.run(notebook="notebooks/PopulationDDMHMM.jl")'
```

## 5. Notebook map

| Notebook | Purpose |
|----------|---------|
| `DataPreprocess.jl` | Build the cleaned trial-level dataset used by everything downstream. |
| `FitDDMHMMs.jl` | Headless DDM-HMM fitter (also driven by `cluster/ddmhmms.sh`). |
| `CrossValidationLoop.jl` | Cross-validated state-count selection. |
| `PlotConstrainedBIC.jl` | BIC summaries and state-count selection figure. |
| `GLM_HMM.jl`, `HMM_DDM.jl` | GLM-HMM fits and the DDM-HMM head-to-head setup. |
| `PopulationDDMHMM.jl` | Population-level analyses, parameter contrasts, RM-ANOVA, post-hocs. |
| `PosthocDDMHMM.jl` | Per-rat post-hoc analyses of fitted DDM-HMMs. |
| `ModelCompFigure.jl` | GLM-HMM vs DDM-HMM alignment, NMI permutation tests, BH-FDR. |
| `MiscFigures.jl` | Miscellaneous supplementary panels. |
| `Rat_Daily.jl` | Per-rat and daily exploratory views. |
| `eDDM.jl`, `eDDM_posthoc.jl` | Extended-DDM variants and follow-up. |
| `lightonoff_figure_BF.ipynb` | Light on vs. off experiment: psychometric curves, accuracy, median RT, DDM parameters, empirical vs. simulated RT (Python; see §7). |

### Analysis scripts

Plain Julia scripts: `julia --project=notebooks notebooks/<Script>.jl` from the
repository root. Slow fits run as SGE array jobs via the
[cluster wrappers](#cluster-scripts).

| Script | Purpose |
|--------|---------|
| `FitConstrainedDDMHMMs.jl` | K = 4 DDM-HMM fitter for each tying config (`full`, `τ`, `a₀`, `τ+a₀`, `v`, `B`), Baum–Welch, scored by BIC. Also the shared fitting code other scripts `include`. |
| `FitOneRat.jl` | Runs `FitConstrainedDDMHMMs.jl` for one rat, as one array task. |
| `FitOneRatGradient.jl` | Same configs as above, fit by direct L-BFGS on the marginal likelihood instead of Baum–Welch. |
| `DirectGradientDDMHMM.jl` | Single-rat test of the direct-gradient fitter (30 restarts). |
| `MergeBicSummaries.jl` | Combines the per-rat BIC CSVs into `results/final_ddmhmms/bic_summary.csv`. |
| `ConvertConstrainedToDDMHMMFit.jl` | Re-saves the final constrained fits in the `ddmhmms/*_compat.bson` format that the older notebooks read. |
| `ExtractStateParameters.jl` | Per-rat, per-state DDM parameters, posterior-weighted behavior and psychometric/chronometric curves from the final K = 4 fits. Every state-level figure reads its output. |
| `PlotStateComparability.jl` | Cross-animal comparability of states: drift against accuracy rank, within-rat Kendall τ, and accuracy against v·B. |
| `PlotStateBehavior.jl` | Behavior conditioned on state: psychometric functions, RT by rank, and psychometric slope by rank. |
| `StateEngagementITI.jl` | Whether the states predict trial initiation (ITI, trial rate, breaks), which the model never sees. |
| `PlotStateEngagementITI.jl` | Figure for the analysis above. |
| `StateOccupancyByHour.jl` | Posterior occupancy of each state by hour from lights-on, with the paper-wide accuracy rank. |
| `PlotFigure5.jl` | Figure 5 (composed SVG plus single panels in `figure5_panels/`): occupancy by hour, dark/feeding enrichment, parameters by rank with RM-ANOVA + Holm post-hocs, rat × rank heatmaps. |
| `ParameterRecovery.jl` | Parameter recovery: simulate from each rat's final fit, refit blind, at full size and 10/25/50 % of sessions. |
| `PlotParameterRecovery.jl` | Parameter-recovery figure and summary tables. |
| `MLDDMRecovery.jl` | Parameter recovery for the multilevel DDM: simulate each rat's own trial count from its exact fit (`eddm_exact/`), refit blind, plus a truth-initialised fit and quadrature check. |
| `PlotMLDDMRecovery.jl` | Multilevel-DDM recovery figure (true vs. recovered m and σ0) and summary tables. |
| `StateSweepDaily.jl`, `MergeStateSweep.jl` | Sweeps K = 1…5 on the session-based ("daily") animals and records full-data logL, AIC and BIC. |
| `CrossValidateStatesDaily.jl`, `MergeStateSweepCV.jl` | Session-blocked 5-fold cross-validation over K = 1…5 for the same animals. |
| `PlotStateSweepDaily.jl`, `PlotStateSweepCV.jl` | Plots logL/BIC against K and held-out logL against K. |
| `CrossValidateVTied.jl`, `CompareVTiedVsFull.jl` | Compares tied-drift and full fits: held-out logL, and how the other parameters compensate when `v` is tied. |
| `eDDMExact.jl` | Exact maximum-marginal-likelihood refit of the per-rat eDDM, replacing the variational fit in `eDDM.jl`. Writes `results/eddm_exact/`; `eDDM_posthoc.jl` reads it with `fit_source = :exact`. Merge with `eDDMExact.jl merge`. |
| `SessionSplitDDM.jl` | Within- vs. between-session control: rat-level DDM, per-session DDMs and K = 4 DDM-HMM fit on the first 80% of each session, scored on the last 20%. Writes `results/session_cohort/split_<group>/`. |
| `SessionCohortSummary.jl` | Joins held-out results for both cohorts (DDM-HMM K = 1…5, shuffled mixture, multilevel DDM, within-session split), paired Wilcoxon tests, within-session switching from held-out Viterbi paths. Writes `results/session_cohort/`. |
| `SessionCohortACF.jl` | Within-session RT autocorrelation, real vs. simulated from each rat's full-data DDM-HMM and multilevel DDM, both cohorts. Writes `results/session_cohort/rt_acf_by_rat.csv`, `rt_acf_error.csv`. |
| `PlotSessionCohortFigure.jl` | Session-vs-24 h figure: held-out gain vs. each competitor, and RT autocorrelation model vs. data. Writes the figure and per-panel SVGs to `results/session_cohort/panels/`. |
| `PlotStateGenerality.jl` | Whether states are comparable across animals.
| `FitTimeOfDayDDM.jl` | Time-of-day baseline: single-state DDM with Fourier-in-clock-time parameters (H = 0…3; `VARY_TAU=1` also varies τ), same folds as the 24 h CV, plus an all-data fit for BIC. Merge with `FitTimeOfDayDDM.jl merge`. |
| `CompareTimeOfDayDDM.jl` | Held-out logL and BIC of the best time-of-day DDM vs. the K = 4 DDM-HMM, per rat. Set `VARY_TAU=1` for the τ-varying fits. |
| `TimeOfDayFloorCheck.jl` | Repeats the held-out comparison without trials that hit the WFPT density floor (RT ≤ τ). |
| `PlotTimeOfDayComparison.jl` | Held-out gain over the DDM for the time-of-day DDM and the DDM-HMM, with and without floored trials, and the all-data BIC difference. |

## 6. Reproducing the published figures

Schematic panels were drawn in BioRender or Illustrator and have no code.

### Main figures

| Figure | Panels | Produced by | Output files |
|---|---|---|---|
| **Fig. 1**: Live-in operant facility and task | A–C | *schematics, no code* | none |
| | D | `MiscFigures.jl` §2 | `rat_trial_time_histogram.svg` |
| | E | `MiscFigures.jl` §3 | `rat_daily_acc.svg` |
| **Fig. 2**: Individual variability and diurnal modulation | A–C | `R/GAMS_Flashes_24Hour.R` | `ranked_acc.svg`, `ranked_rt.svg`, `ranked_trials.svg` |
| | D–F | `R/GAMS_Flashes_24Hour.R` | `flashes_acc_vs_tod_marginal.pdf`, `flashes_rt_vs_tod_marginal.pdf`, `flashes_trials_rate_marginal.pdf` |
| **Fig. 3**: Accurate account of behavior | A (cross-validation) | `CrossValidationLoop.jl` | writes `results/`; plotted inline |
| | B–D (RT fit, Q–Q, accuracy) | `PopulationDDMHMM.jl` §12 | `rt_distributions_by_rat.svg`, `qq_population_rts.svg`, `accuracy_fit_by_rat.svg` |
| **Fig. 4**: Fit for an individual rat | A–G | `PosthocDDMHMM.jl`, with `rat = "Remy"` | `posthoc_remy_*.svg` |
| **Fig. 5**: States across the 24-hour cycle | all | `ExtractStateParameters.jl`, `StateOccupancyByHour.jl`, `PlotFigure5.jl` | `final_ddmhmms/figure5_state_ddm.svg`, `final_ddmhmms/figure5_panels/*.svg` |
| **Fig. 6**: Held-out prediction and RT serial dependence, session-based and 24-hour rats | all | `SessionCohortSummary.jl`, `SessionCohortACF.jl`, `PlotSessionCohortFigure.jl` | `session_cohort/session_cohort_figure.svg`, `session_cohort/panels/*.svg`, `heldout_stats.csv`, `rt_acf_r2.csv` |

### Supplementary figures

| Figure | Produced by | Output files |
|---|---|---|
| **SF1**: Training procedure and dataset summary | *schematic + summary table, no code* | none |
| **SF2**: Individual GAM fits, reaction time | `R/GAMS_Flashes_24Hour.R` | `flashes_rt_facet.svg` |
| **SF3**: Individual GAM fits, accuracy | `R/GAMS_Flashes_24Hour.R` | `flashes_acc_facet.svg` |
| **SF4**: Individual GAM fits, trial production | `R/GAMS_Flashes_24Hour.R` | `flashes_trials_facet.svg` |
| **SF5**: RT distributions | `PopulationDDMHMM.jl` §12 | `rt_distributions_by_rat.svg` |
| **SF6**: Recovery of DDM-HMM parameters and states | `ParameterRecovery.jl`, `PlotParameterRecovery.jl` | `parameter_recovery/parameter_recovery.svg`, `recovery_long.csv`, `recovery_summary.csv`, `recovery_scaling.csv` |
| **SF7**: Example fit for an expert rat | `PosthocDDMHMM.jl`, with `rat = "1062"` | `posthoc_1062_*.svg` |
| **SF8**: State parameter structure across animals | `ExtractStateParameters.jl`, `PlotStateGenerality.jl` | `final_ddmhmms/state_generality.svg` |
| **SF9**: DDM-HMM vs. time-of-day DDMs | `FitTimeOfDayDDM.jl`, `CompareTimeOfDayDDM.jl`, `TimeOfDayFloorCheck.jl`, `PlotTimeOfDayComparison.jl` | `tod_ddm_vary_tau/tod_vs_hmm.svg`, `tod_ddm{,_vary_tau}/tod_vs_hmm_{cv,bic}.csv`, `tod_ddm_vary_tau/floor_check.csv` |
| **SF10**: DDM parameter regressions | `PopulationDDMHMM.jl` §6–§7 | `beta_forest_population.svg`, `beta_forest_population_rt.svg`, `acc_pred_population_rankcolored.svg`, `rt_pred_population_rankcolored.svg` |
| **SF11**: BIC model comparison | `PlotConstrainedBIC.jl`, after `FitOneRat.jl` and `MergeBicSummaries.jl` | `bic_heatmap_from_full.svg`, `bic_change_from_full_box.svg`, `bic_winners.csv` |
| **SF12**: States, task engagement and work cessation | `ExtractStateParameters.jl`, `StateEngagementITI.jl`, `PlotStateEngagementITI.jl` | `final_ddmhmms/state_engagement_iti.svg`, `state_engagement_*.csv`, `state_bout_profile.csv` |
| **SF13**: Drift rate under high contrast | `lightonoff_figure_BF.ipynb` (Python, §7). The contrast-manipulation DDMs were fit with the [`rddm`](https://github.com/gkane26/rddm) R package (QMPE), as described in the paper's Methods; the notebook loads those fits from `data/ddm_fits.csv` and does not refit. <!-- REVIEW: confirm the SF13 panels come from this notebook. --> | `lightonoff/{psychometric,accuracy,median_rt,ddm_parameters,rt_distribution}.pdf`, `lightonoff/paired_tests.csv` |
| **SF14**: Multilevel DDM fits by exact marginal likelihood | `eDDM_posthoc.jl` §2–§3 | `eddm_exact/eddm_elbo_history_by_rat.svg` (fit summary for exact fits), `eddm_exact/eddm_hyperparams_by_rat.svg` |
| **SF15**: DDM-HMM and GLM-HMM find similar dynamics | `ModelCompFigure.jl` §4–§6 | `model_comparison_lift_heatmap.eps`, `group_null_hist.eps`, `zscores_by_animal.eps` |
| **SF16**: GLM-HMM states align with task structure | from the GLM-HMM fits (`GLM_HMM.jl`) | plotted inline |
| **SF17**: GLM-HMM state structure in an expert rat | `ModelCompFigure.jl` §7 | `null_1065.eps`, `null_Draco.eps`, `logp_by_animal.eps` |

Scripts are listed in run order. Output paths are relative to `results/`. The
plotting scripts also write a `.png` next to every `.svg`.

### The final K = 4 fits

The analysis scripts read the 18 final K = 4 tied-full fits in
`results/final_ddmhmms/final_ddmhmms/`, not `ddmhmms/`. They come from
`FitOneRat.jl` (Baum–Welch) and `FitOneRatGradient.jl` (direct gradient), in
three BSON layouts, all of which the scripts load directly.
<!-- REVIEW: say how the fit for each rat was picked (best logL across the two pipelines?). -->
`ConvertConstrainedToDDMHMMFit.jl` rewrites them for the older notebooks
(`results/final_ddmhmms/ddmhmmfit_compat/`).

### Supplementary analyses

None of these is a manuscript figure.

| Script | Purpose | Output |
|---|---|---|
| `MLDDMRecovery.jl`, `PlotMLDDMRecovery.jl` | Parameter recovery for the multilevel DDM. | `mlddm_recovery/mlddm_recovery.svg`, `recovery_summary.csv`, `recovery_long.csv`, `recovery_stats.csv` |
| `ExtractStateParameters.jl`, `PlotStateComparability.jl` | Cross-animal comparability of states. | `final_ddmhmms/state_comparability.svg` |
| `ExtractStateParameters.jl`, `PlotStateBehavior.jl` | State-conditioned behavior. | `final_ddmhmms/state_behavior.svg` |
| `StateSweepDaily.jl`, `MergeStateSweep.jl`, `PlotStateSweepDaily.jl`; `CrossValidateStatesDaily.jl`, `MergeStateSweepCV.jl`, `PlotStateSweepCV.jl` | Choosing K in session-based animals. | `ddm_hmm_state_sweep/ll_vs_K_per_rat.svg`, `ll_gain_vs_K.svg`, `bic_vs_K_per_rat.svg`, `state_sweep_winners.csv`; `ddm_hmm_state_sweep/cv/cv_test_ll_vs_K.svg`, `cv_test_ll_gain_vs_K.svg`, `cv_train_vs_test_ll.svg`, `cv_state_sweep_winners.csv` |
| `eDDM_posthoc.jl` §4–§6 | Trial-parameter and RT autocorrelation under the multilevel DDM (fits from `eDDMExact.jl`). | `eddm_exact/eddm_trial_param_acf.svg`, `eddm_exact/eddm_rt_acf.svg`, `eddm_exact/eddm_rt_acf_ppc.svg` |
| `Rat_Daily.jl` §2–§5 | Session-based rats: RT distributions, posterior decoding and population RT autocorrelation. | `rat_daily_acf_ppc.svg`; the rest plotted inline |
| `CrossValidateVTied.jl` | Held-out logL for full vs. tied-drift fits. | `ddm_hmm_constrained/cv_*_fold*.csv` |
| `CompareVTiedVsFull.jl` | How the other parameters compensate when drift is tied across states. | `ddm_hmm_constrained/v_tied_compensation/` |
| `DirectGradientDDMHMM.jl` | Single-rat check of the direct-gradient fitter. | `ddm_hmm_constrained/direct_gradient_<rat>/` |
| `TimeOfDayParameterCurves.jl` | DDM parameters by hour from lights-on: the DDM-HMM's posterior-weighted trial parameters vs. the time-of-day DDM's curves, and the fraction of the HMM's trial-level parameter variance explained by hour. | `tod_ddm_vary_tau/param_curves_long.csv`, `param_variance_by_hour.csv` |
| `PlotTimeOfDayParameterCurves.jl` | Figure for the analysis above: one example rat, then all rats with each curve centred on its own daily mean. | `tod_ddm_vary_tau/param_curves.svg` |
| `SessionCohortPredictRT.jl` | One-step-ahead E[RT] on held-out sessions: DDM-HMM, multilevel DDM, running mean. Not in the figure: the running mean matches the DDM-HMM on raw R²; the DDM-HMM wins within session. | `session_cohort/predict_rt_by_rat.csv` |

`results/ddm_hmm_constrained/` and `results/ddm_hmm_gradient/` are gitignored,
so `CrossValidateVTied.jl`, `CompareVTiedVsFull.jl` and `DirectGradientDDMHMM.jl` only have
outputs on a machine where they have been run. The time-of-day per-rat fits
(`tod_ddm*/per_rat/`) are gitignored too; the merged summaries are tracked.

### Cluster scripts

SGE wrappers in [`cluster/`](../cluster/). Each `cd`s to a hard-coded project
path; edit that and the `#$ -P` project before `qsub cluster/<wrapper>.sh`.

| Wrapper | Runs | Array over |
|---|---|---|
| `ddmhmms.sh` | `FitDDMHMMs.jl` | none |
| `run_constrainedDDMHMM.sh`, `run_constrainedDDMHMM_array.sh` | `FitConstrainedDDMHMMs.jl`, `FitOneRat.jl` | rats |
| `run_directGradient.sh`, `run_directGradient_array.sh` | `DirectGradientDDMHMM.jl`, `FitOneRatGradient.jl` | rats |
| `submit_directGradient_subset.sh` | `FitOneRatGradient.jl` | a subset of rats |
| `run_parameterRecovery.sh` | `ParameterRecovery.jl` | recovery tasks |
| `run_mlddmRecovery_array.sh` | `MLDDMRecovery.jl` | rat × rep (needs `eddm_exact/` fits) |
| `run_stateSweepDaily_array.sh` | `StateSweepDaily.jl` | daily rats |
| `run_crossValidateStatesDaily_array.sh` | `CrossValidateStatesDaily.jl` | rat × fold |
| `run_crossValidateStates24hr_array.sh` | `CrossValidateStatesDaily.jl` (`GROUP=24hr`) | rat × fold |
| `run_crossValidateVTied_array.sh` | `CrossValidateVTied.jl` | rats |
| `run_eDDMExact_array.sh` | `eDDMExact.jl` | rats |
| `run_eDDMExactDaily_array.sh` | `eDDMExact.jl` (`GROUP=daily`) | session rats |
| `run_eDDMExactCV_{24hr,daily}_array.sh` | `eDDMExact.jl cv` | rat × fold |
| `run_cvShuffled_{24hr,daily}_array.sh` | `CrossValidateStatesDaily.jl` (`SHUFFLE=1`, K = 4) | rat × fold |
| `run_sessionSplit_{24hr,daily}_array.sh` | `SessionSplitDDM.jl` | rats |
| `run_timeOfDayDDM_array.sh` | `FitTimeOfDayDDM.jl` (set `VARY_TAU=1` for the τ-varying fits) | rats |
| `run_sessionCohortFinalize.sh` | all session-cohort merges, then `SessionCohortSummary.jl`, `SessionCohortACF.jl` and `PlotSessionCohortFigure.jl` | none (submit with `-hold_jid` on the jobs above) |

After an array job finishes, run the matching `Merge*.jl` script to combine the
per-task outputs.

### Two figures, one notebook

`PosthocDDMHMM.jl` makes both Figure 4 and SF7, set by one variable near the top:

```julia
rat = "1062"     # Supplementary Figure 7 (expert rat)
# rat = "Remy"   # Figure 4 (representative rat)
```

Outputs go to `results/posthoc_<rat>_<panel>.svg`.

### Order of operations

Fitting must precede the figure notebooks. From a clean checkout:

1. `DataPreprocess.jl` builds the processed table (already committed; rerun only if needed).
2. `FitDDMHMMs.jl` fits every animal and writes `ddmhmms/*.bson` (slow; see `cluster/ddmhmms.sh`).
3. `CrossValidationLoop.jl` does state-count selection and writes `results/`.
4. Then, in any order: `PosthocDDMHMM.jl` (Fig. 4, SF7), `PopulationDDMHMM.jl`
   (Fig. 3B–D, SF5, SF10), `ModelCompFigure.jl` (SF15, SF17),
   `eDDM_posthoc.jl` (SF14; needs `eDDMExact.jl` first),
   `PlotConstrainedBIC.jl` (SF11), `MiscFigures.jl` (Fig. 1D, 1E).

The analysis scripts form a second pipeline, rooted at the final K = 4 fits:

1. `FitOneRat.jl` or `FitOneRatGradient.jl` (cluster) write the final K = 4 fits
   to `results/final_ddmhmms/final_ddmhmms/`.
2. `MergeBicSummaries.jl`, then `PlotConstrainedBIC.jl` (SF11).
3. `ExtractStateParameters.jl` writes `state_*_long.csv`. Then, in any order:
   `PlotStateGenerality.jl` (SF8); `StateEngagementITI.jl` then
   `PlotStateEngagementITI.jl` (SF12); `StateOccupancyByHour.jl` then
   `PlotFigure5.jl` (Fig. 5); `PlotStateComparability.jl`; `PlotStateBehavior.jl`.
4. `ParameterRecovery.jl` (cluster), then `PlotParameterRecovery.jl` (SF6). After the
   `eDDMExact.jl` fits: `MLDDMRecovery.jl` (cluster), then `PlotMLDDMRecovery.jl`.
5. `StateSweepDaily.jl` (cluster), `MergeStateSweep.jl`, `PlotStateSweepDaily.jl`.
6. `CrossValidateStatesDaily.jl` (cluster), `MergeStateSweepCV.jl`, `PlotStateSweepCV.jl`.

`PlotConstrainedBIC.jl`, `GLM_HMM.jl`, `HMM_DDM.jl` and parts of `Rat_Daily.jl`
render panels inline in Pluto rather than writing files.

`R/GAMS_Flashes_24Hour.R` is independent of the Julia pipeline and reads
`data/processed_rat_data.csv.gz` directly. It produces Figure 2 and SF2–SF4.

`lightonoff_figure_BF.ipynb` is likewise independent of the Julia pipeline; see
§7.

## 7. Light on / light off notebook (Python)

`lightonoff_figure_BF.ipynb` is a Jupyter notebook, not a Pluto notebook,
and does not use the Julia environment. Its saved outputs were produced
with Python 3.12. It also runs on Python 3.14 with numpy 2.4, pandas 3.0,
scipy 1.17 and matplotlib 3.10, and gives the same statistics.

Install the dependencies:

```bash
pip install numpy pandas scipy matplotlib jupyter
```

Then, from the repository root:

```bash
jupyter lab notebooks/lightonoff_figure_BF.ipynb
```

The notebook locates the repository root itself, so it runs whether Jupyter
is started from the root or from `notebooks/`.

**Inputs** (all in `data/`; columns in [`data/README.md`](../data/README.md)):

| File | Contents |
|------|----------|
| `lightonoff.csv` | Trial-level data for six rats (1066–1069, 1073, 1074). The `light` column is `on` or `off`; light on = low contrast, light off = high contrast. |
| `ddm_fits.csv` | Base-DDM estimates per rat and light condition: `v`, `B` (= a), `tau` (= t0), `a0` (= z). |
| `simulations/<rat> _light-<on\|off>_base_Predictions.csv` | Trials simulated from those DDM fits; the notebook uses the `rt` column. The space after the rat ID is part of the filename. |

The DDM fits and simulations are precomputed. The notebook loads them and
does not refit.

**Outputs** are written to `results/lightonoff/`:

- Figures (PDF and PNG): `psychometric`, `accuracy`, `median_rt`,
  `ddm_parameters`, `rt_distribution`. PNGs are gitignored, as everywhere
  under `results/`.
- Tables (CSV): `psychometric_points`, `no_lapse_fits`, `accuracy_by_animal`,
  `median_rt_by_animal`, `paired_tests`, `rt_distributions`.

## 8. A note on figures

Notebook output will not match the published panels pixel-for-pixel: those
were exported as SVG/EPS and finished in Illustrator. Numbers, statistics and
geometry are the same. Questions: rsenne at bu dot edu.
