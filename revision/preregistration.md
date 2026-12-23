# Pre-registration — revision-1 analyses

Written and committed **before** any revision-1 analysis is run. The commit hash of this file is
its timestamp. Any later change is logged below as a numbered deviation (what, why, when, and
whether it was made before or after seeing the relevant results).

## Fixed baseline (seed 42, committed results)
- Italy 70/15/15 split, `RandomForestClassifier(n_estimators=300, random_state=42)`, LAC score,
  q̂ = ⌈(n+1)(1−α)⌉/n, α ∈ {0.10, 0.05}, per-region `StandardScaler`.
- Mondrian slope terciles from the Italy calibration set: 7.08°, 10.80°.
- Low-slope coverage (90% / 95%): Indonesia 0.772 / 0.784 (n = 167); Washington 0.919 / 0.970 (n = 7,523).
- Every revision script must reproduce these (and `results/coverage_results.csv`) to within 1e-9
  before reporting a variant.

## Primary metrics (reported for every variant)
1. Low-slope empirical coverage per OOD region and nominal level, with a 10,000-resample
   percentile bootstrap 95% CI (point bootstrap; spatial block bootstrap where coordinates exist).
2. Washington-minus-Indonesia low-slope difference with bootstrap CI.
3. Low-slope singleton rate (prediction-set informativeness).
4. Pooled coverage per region.
Secondary: mid/high bin coverage, class-conditional coverage, AUC of the base classifier.

## Variants (WP1 factor ablation)
| ID | Change from baseline |
|---|---|
| 1a | Italy-train scaler applied to Indonesia and Washington |
| 1a′ | 1a without curvature |
| 1b-i | Features: slope, northness, eastness (no curvature) |
| 1b-ii | Features: slope, curvature (no aspect terms) |
| 1b-iii | Feature: slope only |
| 1c | Curvature replaced by total curvature computed with Italy's documented definition from each region's DEM (gated on confirming that definition in Alvioli et al. 2024) |
| 1d | Each point's predictors = focal mean over a square window of side 750 m (slope-unit-equivalent); sensitivity 375 m and 1,500 m |
| 1e | Pseudo-absences resampled with exclusion buffers 0/100/250/500 m (10 draws each) |
| 1f | 1c + 1d combined |
| 1g | Washington restricted to dated records; and to records dated ≥ 2000 |
Cutpoints stay fixed at the Italy-calibration terciles unless a variant changes Italy's own
features (then terciles are recomputed from that variant's Italy calibration slope; slope itself
is unchanged in every variant except 1d, where Italy keeps its slope-unit mean).

## Reading rules (fixed in advance)
- **Gap persists** under a variant: Indonesia low-slope 95% CI upper bound < nominal, at that level.
- **Gap closes**: CI contains or exceeds nominal.
- **Factor share**: (baseline gap − variant gap) / baseline gap, reported per factor; no factor is
  called "the cause" — reported as "accounts for X% of the gap under this design".
- **Region contrast persists**: Washington-minus-Indonesia CI excludes zero.
- Results are reported whatever direction they take, including if the low-slope gap closes.
  If the gap closes under a data-construction variant, the paper's framing changes to state that,
  and the abstract/conclusion are revised accordingly.

## Outcome scenarios (decided before results)
- **Gap persists under every data-construction variant** → main claim stands, now with evidence that it
  is not explained by any single construction factor tested; framing stays "composite cross-regional
  shift", geology is not claimed as the isolated cause.
- **Gap narrows but persists** (e.g. spatial support, as in the original grid probe) → report the share
  each factor accounts for; the claim becomes "pooled coverage hides a subgroup failure that partly reflects
  data construction and partly remains unexplained".
- **Gap closes under one variant** → say so in the abstract; the paper's message becomes that a
  data-construction mismatch alone can produce a severe hidden subgroup coverage failure, which is itself a
  practical warning for cross-regional deployment. Nothing is relabelled or dropped.
- **Stronger classifier removes the gap** → report it; the claim narrows to models of the tested strength,
  and the AUC dependence becomes a result.
- **Washington contrast disappears under a variant** → the "two failure modes" framing is narrowed to the
  variants where it holds.

## Other pre-specified analyses
- WP2b: `HistGradientBoostingClassifier`, randomized search (60 configs) on Italy train only,
  5-fold stratified CV, selection by Brier score; Italy test read once.
- WP2c: in-domain spatially blocked 5-fold CV AUC; Italy 4 vs 19 features, Indonesia 4 vs 11,
  Washington 4.
- WP3a: one-sided exact binomial, H1: coverage < nominal; Clopper–Pearson one-sided 95% upper bound;
  BH correction re-run on the same four-test family.
- WP3b: 200 random 50/50 splits of Indonesia + spatial-block halves; discovery = feature with the
  largest |SHAP| ratio (failure / covered) at 95%; confirmation = Mondrian coverage on the other half.
- WP3e: quartiles, quintiles (Italy calibration), fixed thresholds 5, 7, 10, 15, 20°, cumulative
  slope < t for t = 3…20°.
- WP3f: randomized APS (Romano et al. 2020) with 20 random-seed repeats; class-conditional LAC.
- WP4: three arms (source-only, target-only, mixed) on identical test partitions; pooled 20×20,
  low-slope 30×20.
- WP5 (exploratory, labelled as such): weighted conformal with domain-classifier weights; reverse
  transfer from Washington.

## Added uncertainty analysis
- Crossed bootstrap (Italy split seed × Indonesia point) for low-slope coverage at 90%/95%, using the 21
  seeds of `split_seed_sensitivity.py`; reported next to the point bootstrap.

## Multiplicity
Family 1 (pooled coverage validity) and Family 2 (SHAP per-feature) keep their BH corrections.
All WP1/WP3e variants are descriptive sensitivity analyses with unadjusted CIs, stated as such.

## Deviations log
1. 2026-10-12, before any revision-1 analysis was run: added "Outcome scenarios" and the trivial
   always-both-classes reference set (carried over from the Blue Carbon revision plan). No results seen.
2. 2026-10-12, before any revision-1 analysis was run: added the crossed seed × point bootstrap and
   raster-integrity assertions (from the author's writing guide §5.1–5.2). No results seen.
3. 2026-10-12, AFTER seeing variant 1a (Italy scaler): added exploratory variant "1a-hybrid"
   (slope/aspect on the Italy scale, curvature standardized per region then mapped to Italy's scale),
   because 1a mixes two changes (slope units and the incompatible curvature scale). Post-hoc;
   labelled EXPLORATORY in every table. Also added class-conditional low-bin coverage columns
   (R3.9, already pre-registered as WP3d) to the WP1a/b output.

4. 2026-10-12, after WP5b: added an in-distribution reference for class-conditional coverage
   (Italy test, slope terciles; low-slope landslide coverage 0.860 / 0.917 at 90 / 95 %), because the
   reverse-transfer run showed low-slope landslide under-coverage even on Washington's own test split.
   Descriptive baseline, no new test; reported so cross-regional class-conditional drops are read
   against the in-distribution level that marginal (non-class-conditional) conformal already allows.
5. 2026-10-12, before the variant was run: inventory-dating variant 1g changed from "Washington restricted to
   dated records" to a comparison of landslide-class coverage between dated and undated records, because only
   476 of 12,190 Washington landslide records carry an event date (too few for a balanced dataset).

6. 2026-10-12, after a blind reviewer-panel simulation of the revised manuscript and BEFORE any of the following
   was computed: added round-2 checks. (a) Recalibration efficiency: for every arm/k of WP4, mean set size,
   singleton rate, singleton accuracy and landslide-class coverage, on the same partitions and draws (gate:
   coverage identical to rev1_wp4 outputs). Reading rule fixed now: if target-only sets in the low-slope
   stratum are two-class for more than 80 % of points, the remedy is described as restoring validity by
   returning uninformative sets, not as a repair of the classifier. (b) Spatial-block intervals for the fixed
   15–20° stratum and for the Washington-minus-Indonesia low-slope difference under both schemes and both
   levels. (c) Block-size sensitivity (6, 12, 24 km) with the number of occupied blocks per failing stratum.
   (d) BH correction over all pooled one-sided tests of Table 3 plus the two z-tests (one family).
   (e) Crossed split × point bootstrap for pooled coverage (21 seeds). (f) Landslide-class coverage for every
   factor-decomposition row (already computed; reported). All descriptive except (d).

7. 2026-10-13, after a second blind panel simulation and BEFORE any of the following was computed: (a) 12 km spatial
   block-bootstrap intervals for the factor-decomposition rows (Fig. 9, Table S3), replacing point intervals where the
   points are those of the main analysis; reading rule unchanged (filled marker = interval below nominal).
   (b) Low-slope recalibration repeated with spatially blocked partitions (12 km blocks assigned whole to test or
   calibration pool), same arms, k and draws; reported next to the point-random design. (c) Figure 7 overlaid with
   binned empirical coverage (Mondrian thresholds) and n per bin. (d) Clopper-Pearson intervals and counts for the
   headline landslide-class coverages. (e) Drop-column blocked-CV AUC for the aspect terms per region.
   (f) The pre-registered Italian-scaler variants 1a and 1a' reported at stratum and landslide-class level (already
   computed on 2026-10-12, commit 187954b, never reported in the manuscript). All descriptive.

8. 2026-10-13, after a third blind panel simulation and BEFORE the following was computed: (a) class-conditional
   (label-Mondrian) target-only calibration inside the low-slope stratum, same partitions and draws as WP4;
   (b) AUC under both harmonization schemes, overall and within the low-slope stratum; (c) split-sample confirmation
   re-read with an interval criterion (share of evaluation halves whose 95% upper bound is below nominal).
   Descriptive. Presentation: SHAP diagnosis, sliding-window figure and set-efficiency table moved to the supplement.
   (d) landslide type (Washington LS_Type) and polygon source slope (Indonesia) for low-slope landslides; descriptive.

9. 2026-10-13, after the author asked for content-level strengthening and BEFORE the following was computed:
   (a) Shift-type diagnostics per harmonization scheme and target region: cross-validated domain-classifier AUC
       (logistic and gradient boosting) between source and target features, pooled and within the low-slope stratum;
       within the low-slope stratum, landslide share, mean predicted landslide probability and Brier score, against the
       Italian test set. Reading: aligned covariates (domain AUC near 0.5) with a large gap between predicted and
       observed landslide share indicate a change in P(y|x) (concept shift), which no label-free reweighting can correct.
   (b) Label-free warning signal: for every slope tercile x region x scheme x nominal level x Italian split (21 seeds),
       singleton excess = target singleton rate minus the Italian test singleton rate in the same tercile (same seed,
       same thresholds), against the coverage shortfall (nominal minus coverage). Fixed reading rule: the signal is called
       useful only if Spearman rho >= 0.5 between excess and shortfall AND the AUC of excess for detecting a shortfall
       of more than 3 points is >= 0.80; otherwise it is reported as not supported. Conditions are not independent
       (shared seeds and regions), so no p-values are reported; leave-one-region-out and leave-one-scheme-out
       checks are reported. Exploratory.

10. 2026-10-17, after a reviewer-style self-audit (paper-audit, 13 Oct) and BEFORE any of the following was computed:
   (a) Warning-signal decomposition. In binary LAC with no empty sets, two-class sets always cover, so
       coverage = 1 − s·e (s: singleton share, e: share of singletons that are wrong). For every condition of
       rev1_wp9_warning_conditions.csv, the drop relative to the same Italian tercile, cov_it − cov_t, splits exactly
       into a confidence part (s_t − s_it)·e_it and an error-rate part s_t·(e_t − e_it). Gate: no empty sets, and
       1 − s·e reproduces every stored coverage within 1e-9. Reading rule: the manuscript states that the
       excess–shortfall association is partly algebraic in every case; the signal is described as carrying
       information beyond that link only if, in the failing conditions (shortfall > 3 points), the error-rate part
       is positive in at least 75 % of them (target singletons are wrong more often than source singletons, not only
       more numerous). Otherwise it is described as a confidence indicator whose link to the shortfall is largely
       mechanical. Descriptive; no p-values.
   (b) Label-shift weighted conformal inside the low-slope stratum, class weights w(y) = π_t(y)/π_s(y) applied to the
       Italian low-slope calibration scores: (i) oracle π_t (observed target landslide share; not available in
       deployment, an upper bound), (ii) label-free π_t from black-box shift estimation with the Italian
       calibration confusion matrix. Cells: Indonesia per-region, Washington source-unit (failing), and their
       passing counterparts; 90 % and 95 %; seed 42; 12 km block intervals. Reading rule: if the oracle weights do
       not bring the failing stratum's block interval to nominal AND do not raise its landslide-class coverage to
       at least the Italian in-distribution reference (0.86/0.92), the failure is reported as not explained by a
       change in class proportions alone (consistent with a change in P(y|x)). If they do, the manuscript reports
       label shift as a sufficient label-free (BBSE) or label-requiring (oracle) remedy, whichever applies.
       Exploratory.
   (c) Small-cluster intervals for the two failing low-slope cells and the 15–20° band at 6/12/24 km: cluster-robust
       ratio-estimator interval (CR1, t with G−1 df) and wild cluster bootstrap (Rademacher weights, 9,999 draws).
       Reading rule: a cell is described as below nominal under spatial dependence only for block sizes at which
       all three intervals (percentile block bootstrap, CR1-t, wild) exclude nominal; the text is narrowed to
       those block sizes otherwise. Descriptive.

11. 2026-10-20, after an independent reviewer simulation (statistics, geoscience and editor seats; minor revision from
    all three) and BEFORE any of the following was computed. Both analyses are evaluation-only: the trained model,
    the Italian calibration set, the Mondrian cutpoints and both scalers are those of the main analysis (seed 42);
    only the Washington evaluation points change. Quantities, both schemes, 90 % and 95 %: pooled coverage;
    low-slope stratum coverage with a 12 km block-bootstrap interval (10,000 resamples, as rev1_wp7_block_factor.py);
    low-slope landslide- and non-landslide-class coverage; point counts.
   (a) Washington without depositional fans (geoscience seat, major 2). Drop the landslide points whose USGS LS_Type
       is 'fan' (type mapping and its gate as in rev1_wp8_by_type.py). Variant a1: pseudo-absences unchanged;
       variant a2: the same number of pseudo-absences removed at random (seed 42) to keep the 1:1 design.
       Reading rule: if, under source-unit scaling at 95 %, the low-slope block interval still lies below nominal in
       both variants, the manuscript states that the Washington stratum failure is not explained by fan deposits
       alone. If it reaches nominal in either variant, the manuscript states that the Washington stratum failure is
       carried by fan deposits, and the Abstract and Conclusion are narrowed accordingly. The Washington-trained
       in-region reference is not recomputed (it needs a new model); this is stated.
   (b) Washington pseudo-absences restricted to the neighbourhood of the mapped inventory (geoscience seat, major 3).
       The Bulletin 82 mapping footprint is not available as a polygon, so proximity is the proxy: keep the
       pseudo-absences whose nearest dataset landslide point is within 1 km (b1) or 2 km (b2); landslide points
       unchanged. Reading rule: if, under source-unit scaling at 95 %, the low-slope block interval lies below nominal
       for both radii, the manuscript states that the failure is not an artefact of pseudo-absences drawn far from
       the mapped landslides. Otherwise the failure is described as sensitive to the pseudo-absence domain, and the
       Abstract and Conclusion are narrowed accordingly.
    Both are exploratory, reported in a supplementary table and one paragraph in Section 4.6, whatever the outcome.
