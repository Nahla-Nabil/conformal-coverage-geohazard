# Cross-Regional Coverage Behavior in Conformal Prediction for Landslide Susceptibility: Evidence from Two Domain Shifts

Analysis code, result files and figures for the paper of the same title, accepted for publication in
*Geodata and AI* (Elsevier) on 23 December 2026. The article will be open access under CC BY 4.0; its DOI and
citation will be added here once it is published.

## At a glance

<p align="center">
  <img src="figures/graphical_abstract_elsevier.png" alt="Graphical abstract: pooled coverage passes, gentle-slope landslides are missed, the model under-predicts them, an excess of single-label sets flags the stratum and 20-100 target labels repair it" width="100%">
</p>

A random forest is split-conformally calibrated (LAC score) on slope units from Umbria, Italy, and evaluated on
Pacitan, Indonesia and the North Cascades, Washington, USA, under two ways of putting target features on the source
scale (per-region and source-unit scaling). The standard check, pooled coverage on the target region, passes within a
few points, while the landslides in a low-slope stratum are mostly left out of the prediction sets.

## Key results (95% nominal)

| Finding | Indonesia (per-region scaling) | Washington (source-unit scaling) | Reference |
|---|---|---|---|
| Pooled shortfall, mean over 21 training splits | 0.6–3.3 points, all regions and schemes | | Table 3, Table S5 |
| Low-slope stratum coverage [12 km block interval] | 0.784 [0.654, 0.889] | 0.909 [0.891, 0.924] | Table 4 |
| Low-slope landslides covered | 0.10 (4 of 40) | 0.62 | Italy in distribution: 0.92 |
| Single-label sets in the failing stratum | 90% | 62% | Section 4.2, Table S10 |
| Label-free warning (singleton excess vs shortfall, 504 conditions) | Spearman ρ = 0.77, AUC 0.89; 74% of the shortfall is arithmetic | | Figure 10, Table S16 |
| Covariate- or label-shift weighting | does not repair | does not repair | Section 4.9, Table S15 |
| Washington without depositional fans (pre-registered deviation 11) | | stratum 0.991 [0.987, 0.994]; remaining low-slope landslides 0.75 (Washington-trained model: 0.80) | Section 4.6, Table S17 |
| Calibration on 20–100 labelled low-slope target points | 0.955–0.976 (landslides 0.82–0.90) | 0.953–0.977 (landslides 0.81–0.91) | Figure 9, Table S7 |

Which region fails depends on the harmonization step for tree ensembles; the pre-registered Italian-scaler variants
reproduce the reversal. Of the data-construction factors changed one at a time, only slope-unit-scale averaging
substantially reduces the failure. The Washington stratum failure is carried by depositional fans, a landslide type
absent from the Italian labels; it is not caused by pseudo-absences drawn far from the mapped landslides.

## Study design

<p align="center">
  <img src="figures/fig0_workflow.png" alt="Study workflow: three datasets reduced to four shared features under two harmonizations, random forest and split conformal calibration on Italy, five analysis branches" width="62%">
</p>

<table>
  <tr>
    <td width="50%"><img src="figures/fig_study_area_map.png" alt="Study areas: Umbria slope units, Pacitan points, North Cascades points"></td>
    <td width="50%"><img src="figures/fig_slope_overlap_real.png" alt="Slope distributions of the three regions as seen by the model under the two harmonization schemes"><br>
      <sub><b>Why harmonization matters.</b> Indonesia's mean slope (18.9°) is about twice Italy's (9.7°); under
      per-region scaling a 5° Indonesian slope is presented to the model as 2.4°. Left: study areas (basemaps: Esri).</sub></td>
  </tr>
</table>

## Main figures

<table>
  <tr>
    <td width="50%"><img src="figures/fig_rev1_terciles_two_schemes.png" alt="Coverage by slope tercile under both schemes"><br>
      <sub><b>The failure moves with harmonization.</b> Coverage by slope tercile; filled markers: 12 km block interval
      below nominal.</sub></td>
    <td width="50%"><img src="figures/fig_rev1_conditional_coverage.png" alt="Coverage along slope by class"><br>
      <sub><b>It falls on landslides on gentle slopes.</b> Coverage along slope, landslide and non-landslide points.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="figures/fig_rev1_warning_signal.png" alt="Label-free warning signal: singleton excess against coverage shortfall"><br>
      <sub><b>Visible without labels.</b> Excess of single-label sets over the source against the coverage shortfall,
      504 conditions.</sub></td>
    <td width="50%"><img src="figures/fig_rev1_recalibration_3arm.png" alt="Source-only, target-only and mixed recalibration of the low-slope stratum"><br>
      <sub><b>Repaired with target labels.</b> Target-only calibration restores coverage, mostly through
      two-class sets; mixing with source scores does not.</sub></td>
  </tr>
</table>

<details>
<summary>Factor decomposition (Figure 8)</summary>
<p align="center"><img src="figures/fig_rev1_factor_decomposition.png" alt="Low-slope coverage when one data-construction factor is changed at a time" width="70%"></p>
</details>

## Data

| Region | Source | Licence | In this repository |
|---|---|---|---|
| Italy (Umbria), 7,360 slope units | Alvioli et al. (2024), *Earth-Science Reviews* 258, 104927, [10.1016/j.earscirev.2024.104927](https://doi.org/10.1016/j.earscirev.2024.104927); download at [geomorphology.irpi.cnr.it/tools/slope-units](https://geomorphology.irpi.cnr.it/tools/slope-units) | none stated by the source | **not redistributed**; rebuilt locally (below) |
| Indonesia (Pacitan), 1,486 points | Samodra et al. (2024), *Data in Brief* 57, 111155; Mendeley Data [10.17632/vrtx3w6mjd.1](https://doi.org/10.17632/vrtx3w6mjd.1) | CC BY 4.0 | vectors and processed predictors |
| Washington (North Cascades), 24,380 points | Belair, Mirus, Luna & Jones (2019; ver. 3.0, February 2025), USGS *Landslide Inventories across the United States*, [10.5066/P14AJF8I](https://doi.org/10.5066/P14AJF8I); DEM: USGS 3DEP 1/3 arc-second | CC0 1.0 | presence points and processed predictors |

Large rasters and slope-unit geometry are not included (see `.gitignore` for the sources).

## Quick start

```
pip install -r requirements.txt
```

1. Download `input_data_gpkg.zip` from the Italian benchmark page (Data → Benchmark dataset and workflow) and unzip
   it so that `data/italy/gpkg/input_data_gpkg/su_benchmark_final.csv` exists.
2. Rebuild the two combined predictor tables with the Italian rows:
   ```
   python scripts/build_italy_rows.py
   ```
   The script stops unless both tables are byte-identical (SHA-256) to the ones used for the paper.
3. Check that the pipeline reproduces the stored baseline:
   ```
   python -c "import sys; sys.path.insert(0, 'scripts'); import rev1_common; rev1_common.assert_baseline()"
   ```
4. Run any analysis script from the repository root, e.g. `python scripts/rev1_wp3a_block_bootstrap.py`.
   The original-submission scripts that load the saved model (`results/rf_model_italy.joblib`) need
   `python scripts/pipeline_core.py` first; `render_classifier_performance_figure.py` also needs
   `python scripts/classifier_performance.py`, which writes the row-level Italian test predictions locally.

## Reproduction gate

Every revision script imports `scripts/rev1_common.py` and first calls `assert_baseline()`, which re-trains the model
(random_state 42, fixed Italian split) and stops unless the stored pooled and Mondrian coverage values are reproduced
to 1e-9. Scripts that re-run an earlier design additionally assert that their output equals the stored result before
adding anything new. The analyses and their reading rules were fixed in advance in
`revision/preregistration.md`, which also logs every deviation (1–11).

```mermaid
flowchart LR
    D["data/<br/>Italy slope units (rebuilt)<br/>Indonesia, Washington points"] --> C["scripts/rev1_common.py<br/>split, scalers, LAC, Mondrian"]
    C --> G{"assert_baseline()<br/>stored results reproduced<br/>to 1e-9?"}
    G -- "no: stop" --> X["script aborts"]
    G -- yes --> A["scripts/rev1_*.py<br/>analyses (pre-registered,<br/>deviations 1-11 logged)"]
    P["revision/preregistration.md<br/>reading rules fixed in advance"] -.-> A
    A --> R["results/rev1_*.csv"]
    R --> F["scripts/render_*.py<br/>figures/*.png"]
```

## Conventions

- `RANDOM_STATE = 42` throughout; the Italian 70/15/15 split is shared through `scripts/rev1_common.py`.
- Model: `RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)`, selected over logistic regression
  by 5-fold cross-validated Brier score.
- Conformal method: split conformal prediction, LAC score (Sadinle et al., 2019); `conformal_qhat()` takes
  `np.quantile(scores, ceil((n+1)(1-alpha))/n, method='higher')`, one rank above the textbook threshold
  (slightly conservative; see Methods Section 3.4 of the paper).
- Common features: `slope`, `curvature`, `northness`, `eastness`; each region has its own scaler under per-region
  scaling.

## Where each reported result comes from

| Paper item | Script | Result file(s) |
|---|---|---|
| Table 3, pooled tests and Benjamini–Hochberg family | `rev1_wp3_stats.py`, `rev1_wp6_round2_inference.py` | `rev1_wp3a_onesided.csv`, `rev1_wp6_bh_family.csv` |
| Table 4, Figure 6, block intervals | `rev1_wp3a_block_bootstrap.py`, `render_rev1_terciles_two_schemes.py` | `rev1_wp3a_block_bootstrap.csv` |
| Table 5, 21 splits and crossed bootstrap | `rev1_multiseed_crossed.py` | `rev1_multiseed_both_schemes.csv`, `rev1_crossed_bootstrap.csv` |
| Figure 7, conditional and binned coverage | `rev1_wp3bc_splitsample_curves.py`, `rev1_wp7_binned_coverage.py`, `render_rev1_conditional_curves.py` | `rev1_wp3c_conditional_curves.csv`, `rev1_wp7_binned_coverage.csv` |
| Split-sample check (Section 4.4) | `rev1_wp3bc_splitsample_curves.py`, `rev1_wp8_round4.py` | `rev1_wp3b_splitsample*.csv`, `rev1_wp8_splitsample_cp.csv` |
| Figure 8, Table S3, factor decomposition | `rev1_wp1ab_scaler_features.py`, `rev1_wp1cd_support_curvature.py`, `rev1_wp1e_pseudoabsence.py`, `rev1_wp2_models.py`, `rev1_factor_table.py`, `rev1_wp7_block_factor.py`, `render_rev1_factor_forest.py` | `rev1_factor_decomposition_block.csv` and inputs |
| Figure 9, Tables S7, S9, S12, recalibration | `rev1_wp4_recalibration_3arm.py`, `rev1_wp4b_recal_efficiency.py`, `rev1_wp7_recal_blocked.py`, `rev1_wp8_round4.py`, `render_rev1_recal_3arm.py` | `rev1_wp4*.csv`, `rev1_wp7_recal_blocked*.csv`, `rev1_wp8_classcond_recal*.csv` |
| Weighted conformal, reverse transfer (Section 4.9) | `rev1_wp5a_weighted_conformal.py`, `rev1_wp5b_reverse_transfer.py` | `rev1_wp5a_*.csv`, `rev1_wp5b_*.csv` |
| Tables S5, S6 (percentile columns), 15–20° band | `rev1_wp6_round2_inference.py` | `rev1_wp6_*.csv` |
| Table S13 (AUC), Table S14 (landslide type), polygon slopes | `rev1_wp8_round4.py`, `rev1_wp8_by_type.py` | `rev1_wp8_auc.csv`, `rev1_wp8_by_type_washington.csv`, `rev1_wp8_polygon_slope_indonesia.csv` |
| Shift types and label-free warning signal (Section 4.9, Figure 10) | `rev1_wp9_shift_diagnostics.py`, `render_rev1_warning_signal.py` | `rev1_wp9_shift_types.csv`, `rev1_wp9_warning_*.csv` |
| Warning-signal decomposition (Table S16), label-shift weighting (Table S15), small-cluster intervals (Table S6) | `rev1_wp10_warning_decomposition.py`, `rev1_wp10_label_shift.py`, `rev1_wp10_small_cluster.py`; LaTeX tables by `render_rev1_wp10_tables.py` (writes to `revision/drafts/`, create that folder first) | `rev1_wp10_*.csv` |
| Washington without fans; pseudo-absences near the inventory (Table S17, deviation 11) | `rev1_wp11_fans_footprint.py`; table by `render_rev1_wp11_table.py` (writes to `revision/drafts/`) | `rev1_wp11_fans_footprint.csv` |
| Aspect contribution (Section 3.2) | `rev1_wp7_aspect_auc.py` | `rev1_wp7_aspect_auc.csv` |

Scripts without the `rev1_` prefix produced the results of the originally submitted version and are kept for
reference.

## Repository layout

```
scripts/                    Analysis pipeline; rev1_* scripts are the revision analyses, rev1_common.py the shared core,
                            build_italy_rows.py rebuilds the tables that need the Italian benchmark
results/                    Result CSVs (geometry-free); rev1_* belong to the revision
figures/                    Rendered figures, including the graphical abstract
data/                       Indonesia and Washington data; Italian rows are rebuilt locally (see Quick start)
revision/preregistration.md Pre-registration of the revision analyses, with the deviations log
```

## License

MIT License (see `LICENSE`). It covers the analysis code in this repository (`scripts/`) and the derived results and
figures produced by it. It does not cover the source datasets, which remain under their own terms: Italy (Alvioli et
al., 2024; licence not stated by the source, not redistributed here), Indonesia (Samodra et al., 2024, Mendeley Data,
CC BY 4.0) and Washington (Belair et al., USGS data release, CC0 1.0). See "Data" above.
