# Pre-registered protocol: independent final evaluation on freshly generated data

## 1. Status

This protocol was written and committed before any fresh sample was generated. No fresh result has been seen. Everything below is fixed at the protocol commit; changes after it go in the deviation log (Section 8).

## 2. Data

**Generator.** `scripts/d2_generate.py` at the protocol commit.

**Sets, offsets and sizes.**

| Set | Seed offset | Size | Role |
|---|---|---|---|
| `id_fresh` | 40_000_000 | 640 (320 cal + 320 test) | in-distribution calibration and test |
| `ood_epstau_fresh` | 50_000_000 | 200 | OOD, ε/τ shift |
| `ood_T_fresh` | 60_000_000 | 200 | OOD, temperature shift |
| `ood_rib_fresh` | 70_000_000 | 200 | OOD, rib geometry shift |

The development offsets are id 0, ood_epstau 10_000_000, ood_T 20_000_000 and ood_rib 30_000_000. The sample seed is `OFFSET[set] + 1000k + j`, where k is the sample index and j counts feasibility redraws. All seed ranges are disjoint from the development sets.

**Split of `id_fresh`.** `np.random.default_rng(42).permutation(640)`. The first 320 indices (sorted) form the calibration set and the remaining 320 form the test set. The split is stored in `D:\IEEE ACCESS\data\d2\splits_id_fresh.json` (data directory `DATA_DIR` of `src/hero_no/d2nn/dataset.py`).

**Non-converged samples.** The loader rule (`D2Dataset`) drops a sample when its `done` flag is false or its 256² solve did not converge. The counts of valid samples per fresh set are reported.

**Relation to the development data.** The development test split (train 960 / val 160 / cal 320 / test 320) was inspected during development, including the prior revision of 2026-10-14 that moved the L0 linearization from η = 0 to the operating point after a prior-only test R²(η) = −12.3. The 16 FEniCSx verification samples are drawn from that development test split. The fresh sets share no seed with the development test split or with any other development set.

## 3. Frozen objects

- Every run listed in `scripts/d2_queue_r2.json` and every run of the R2 main table.
- `scripts/d2_freeze.py` writes the SHA-256 of each `best.pt` and each `summary.json`, together with the git HEAD, to `outputs/d2eval/r2_freeze_manifest.json`.
- Analysis code is frozen at the manifest commit. `scripts/d2_freeze.py`, `scripts/d2_predict_fresh.py` and the `--profile fresh --runs r2` options are implemented after this protocol commit and are frozen at the manifest commit together with the rest of the analysis code.
- The deviation log (Section 8) starts empty.

## 4. Models evaluated on the fresh sets

The R2 main table. Label → run directory:

| Label | Run directory |
|---|---|
| heronet | `heronet` |
| prior | `prior` |
| mlp | `mlp` |
| pinn | `pinn` |
| unet | `unet__b18k` |
| deeponet | `deeponet__b18k` |
| fno | `fno__b18k` |
| lno | `lno__b18k` |
| fno_res | `fno_res` |

## 5. Inference

Inference runs on CPU with batch size 8, using `best.pt` of each seed, through `scripts/d2_predict_fresh.py`. The ensemble prediction is the mean over seeds 0–4. The prior is one deterministic run.

## 6. Analyses

These repeat the development evaluation with unchanged code, parameters and seeds. All scripts run with `--profile fresh --runs r2`:

- `scripts/d2_collect.py`
- `scripts/d2_conformal.py`
- `scripts/d2_conformal_target.py`
- `scripts/d2_subgroups.py`
- `scripts/d2_significance.py`

**Accuracy.** R² and median relative error e per field and set. Single models are reported as mean ± s.d. over seeds. The prior is a single deterministic run, so the accuracy tables give it no seed s.d.

**Paired tests.** Wilcoxon signed-rank tests with Holm correction. The main family is HERO-NO against {prior, mlp, unet, deeponet, fno, lno, pinn, fno_res}, plus fno_res against fno, over 3 fields and 5 sets: m = (8 + 1) × 3 × 5 = **135**. Confidence intervals use a bootstrap with 2000 resamples and seed 0.

**Conformal prediction.** K = 50 repartitions of the `id_fresh` cal + test pool, drawn with `np.random.default_rng(0)`, with n_cal equal to the number of valid cal samples. Miscoverage levels α ∈ {0.05, 0.10}. Analyses:

- coverage notions (HERO-NO);
- score rules (HERO-NO);
- sup-norm and joint coverage per model (all main-table models);
- reused 64² calibrator applied to the fresh OOD sets and to `id_fresh` test at 128²;
- in-resolution 128² calibration;
- few-shot recalibration with k ∈ {10, 20, 50, 100} on each fresh OOD set;
- subgroups: terciles with edges taken from the training split, marginal and Mondrian.

The target, few-shot and subgroup analyses cover heronet, fno and fno_res.

**Reporting.** Every output of these scripts appears in the main text or the supplement. None is withheld.

## 7. Definitions, claims and decision rule

### 7.1 Definitions

- **Fields.** x_H2 (H2 mole fraction in the support layer), η (overpotential in the anode functional layer), j̃ (normalized transfer-current density in the anode functional layer).
- **Error e.** The per-sample relative L2 error used by the development evaluation (`per_sample_rel_l2` in `src/hero_no/d2eval/stats.py`, as called by `scripts/d2_significance.py`), computed per field on the 5-seed ensemble mean (the prior: its single deterministic run).
- **The five evaluation sets** (they define the m = 135 family together with the 9 pairs and 3 fields):
  1. `id_fresh` test at 64² (key `id_fresh_test`);
  2. `id_fresh` test at 128², CPU inference (key `id_fresh_test_res128_cpu`);
  3. `ood_epstau_fresh`;
  4. `ood_T_fresh`;
  5. `ood_rib_fresh`.
- **Paired test.** Two-sided Wilcoxon signed-rank test (`scipy.stats.wilcoxon`, `zero_method="wilcox"`, via `paired()` in `src/hero_no/d2eval/stats.py`) on the per-sample e of the two models. Holm correction within the m = 135 family. **Significant** = Holm-adjusted p < 0.05. **Direction** = the sign of the rank-biserial correlation reported by `paired()`. Effect sizes reported: rank-biserial, win rate, median ratio, bootstrap CI (2000 resamples, seed 0).
- **Coverage statistics.**
  - Repartition-mean coverage = mean over the K = 50 repartitions.
  - Monte Carlo s.e. = s.d. over the K repartitions / √K (as `cov_se` in `scripts/d2_subgroups.py`).
- **Scores.**
  - joint naive = three per-field sup-norm bands, each calibrated at level 1 − α; a sample is covered when all three fields are covered.
  - joint max = score max_f sup_x r_f / c_f, band for field f = q·c_f, with c_f from the training-split target statistics.
- **Expected split-conformal coverage** with n calibration samples: 1 − ⌊(n+1)α⌋/(n+1). It lies in [1 − α, 1 − α + 1/(n+1)) for ⌊(n+1)α⌋ ≥ 1. It is reported next to every guarantee claim.
- **Run label → directory.** As in Section 4 (fno → `fno__b18k`).

### 7.2 Claims

- **C1.** HERO-NO vs FNO, field η. Significant with direction favouring HERO-NO on all five sets.
- **C2.** HERO-NO vs FNO, field j̃. Significant with direction favouring HERO-NO on at least 4 of the 5 sets.
- **C3.** HERO-NO vs FNO, field x_H2, `id_fresh` test at 64². Significant with direction favouring FNO.
- **C4.** HERO-NO, `id_fresh` pool at 64², each α ∈ {0.05, 0.10}. Both conditions are required:
  - joint-naive repartition-mean coverage < 1 − α − 2 MC s.e.;
  - joint-max repartition-mean coverage ≥ 1 − α − 2 MC s.e.
- **C5.** Mondrian subgroup calibration for heronet, fno and fno_res, with the four covariates, the four scores (three per-field sup-norm and joint max) and tercile edges of `scripts/d2_subgroups.py` (training-split edges), on the `id_fresh` pool, each α ∈ {0.05, 0.10}. Every Mondrian group cell has (1 − α − repartition-mean coverage) / MC s.e. ≤ 2. This is the "max shortfall in s.e." statistic of `d2_subgroups.py`.
- **C6.** HERO-NO, each α ∈ {0.05, 0.10}. All three conditions are required:
  - (a) Reused 64² calibrator applied to `ood_epstau_fresh`, field x_H2 sup-norm: coverage < 1 − α − 2·√(α(1 − α)/n), where n is the number of valid samples of `ood_epstau_fresh`.
  - (b) In-resolution 128² calibration on the `id_fresh` 128² pool: every per-field sup-norm and joint-max repartition-mean coverage ≥ 1 − α − 0.01.
  - (c) Few-shot recalibration with k ∈ {20, 50, 100} on each of the three fresh OOD sets: every per-field sup-norm and joint-max mean coverage over recalibration draws ≥ 1 − α − 0.01.
- **C7.** HERO-NO vs FNO-res, every field and set. Descriptive, with no directional hypothesis. Report Holm-adjusted p, direction and effect sizes. The text states the measured direction where significant and "no significant difference" otherwise. C7 does not gate any headline claim by itself.
- **C8.** FNO-res vs FNO. Same rules as C7.

### 7.3 Decision rule

- A claim **holds** on the fresh evaluation only if its full condition holds: every listed set, α, field and cell.
- Abstract, highlights and conclusion state a claim only if it holds on the fresh evaluation.
- A headline sentence built on a claim that fails on the fresh evaluation is removed or rewritten to state the fresh result.
- The subsection "Independent final evaluation" reports the development value and the fresh value of every claim.
- Where development and fresh results differ in sign or significance, the fresh result governs, and the text states the difference.

## 8. Deviation log

| Date | Change | Reason |
|---|---|---|
| 2026-12-06 | C5 at Monte Carlo s.e. = 0: the ratio (1 − α − repartition-mean coverage) / MC s.e. takes its limit as s.e. → 0⁺, i.e. −∞ (cell passes) if the repartition-mean coverage is ≥ 1 − α and +∞ (cell fails) otherwise. Implemented in `scripts/d2_subgroups.py` (`shortfall_se`, commit b6f27b4). | Section 7.2 left the ratio undefined at s.e. = 0 (e.g. a group band that is infinite, ℓ = 0, gives coverage 1 in every repartition). Set before the freeze manifest and before any fresh prediction. |
| 2026-12-06 | C5 is judged on the full-precision `cov_mean` and `cov_se` stored in `subgroups_a05.json` / `subgroups_a10.json`. The two-decimal ratio in the md and the registry is for display. | A ratio in (2.000, 2.005) prints as 2.00. Set before the freeze manifest and before any fresh prediction. |
| 2026-12-06 | After the freeze and the fresh evaluation, `scripts/d2_numbers_registry.py` gained display IDs for statistics that the frozen analysis already computed, for the development and the fresh (`FRESH.`) outputs. Lookups: `SIG.<pair>.<set>.<field>.rrb` (`rank_biserial`), `.win` (`win_rate`) and `.ci95` (`ci95`, the bootstrap CI of the median of the paired differences) for every pair; `SUB.<model>.<covariate>.<score>.<method>.<α>.worst.se` (`cov_se` of each worst-group cell); `SUB.mondrian.<α>.max_shortfall_cell.{cov_mean,cov_se}` (the cell the md names as the largest shortfall). Derived values, labelled "derived" with the formula and inputs in the entry: `CPN.{joint_naive,joint_max}.<α>.mc_se` (cov_std/√K) and `.c4_thr` (1 − α − 2 MC s.e., C4); `CPS.heronet.ood_epstau.<α>.supnorm.x_h2.c6a_thr` (1 − α − 2√(α(1 − α)/n), C6(a)). Post hoc, labelled "post hoc": `CPT.fewshot.<set>.k100.<α>.mean_sd_posthoc` (s.d. of the 50-draw mean under the exchangeable-split Beta-binomial law, with the 50 draws treated as independent; the draws split the same samples of the set and are positively correlated, so this s.d. is a lower bound) and `CPT.heronet.<set>.k<k>.<α>.<score>.shortfall_sd_posthoc` (for the C6(c) cells below 1 − α − 0.01: their distance below the nominal coverage (k + 1 − ℓ)/(k + 1), in those s.d., and therefore an upper bound on the distance in the actual s.d.). | Section 7.1 requires these effect sizes to be reported; the registry is the display layer (Section 8, 2026-12-06 row 2). The five analysis scripts, `src/hero_no/d2eval/` and the outputs under `outputs/d2eval_fresh/` are unchanged, and every existing registry entry keeps its ID and value. The post-hoc values are context only: no claim and no decision depends on them. |
| 2026-12-08 | `scripts/d2_numbers_registry.py` gained display lookups `SIG.<pair>.<set>.<field>.median_a`, `.median_b` and `.median_diff` for every pair with `.rrb`, development and fresh (`FRESH.`), as stored by the frozen analysis: `median_a` and `median_b` are the medians of the per-sample error of the first- and second-named model; `median_diff` is the median of the paired per-sample differences err(first) − err(second), the point estimate of `.ci95` (not `median_a` − `median_b`). | The text quotes these point estimates. `.ratio` (median per-sample relative change) and `.rel` (`median_diff`/`median_b`) are separate quantities, already registered. Same scope as the 2026-12-06 row 3: lookups only; the five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged, and every existing registry entry keeps its ID and value. |
| 2026-12-09 | `scripts/d2_numbers_registry.py` gained derived result counts for the development and the fresh (`FRESH.`) outputs, labelled "derived" with the formula and inputs in the entry. `CPT.heronet.fewshot_c6c.<α>.{n_cells,n_at_or_above,n_below}`: the HERO-NO cells of C6(c) (k ∈ {20, 50, 100} × the three OOD sets × the four scores, 36 per α) and the number whose mean coverage over the recalibration draws is ≥ 1 − α − 0.01 or below it, as in Section 7.2; `CPT.heronet.fewshot_c6c.total.*` is the sum of these entries over both α. `SIG.heronet_vs_heronet__{S1,S2,T1,T2}.tally.{first_better,second_better,ns}`: for each W1 pair of the ablation family (m = 180), its 12 tests split into Holm-adjusted p < 0.05 with rank-biserial < 0 (the correct-prior model has the lower error), Holm-adjusted p < 0.05 with rank-biserial ≥ 0 (the variant has the lower error) and not significant, the rule of the per-set tally of `scripts/d2_significance.py` applied per pair. | The text states these counts in words (C6(c): 69 of the 72 fresh cells; the S1 tally of W1). The outputs store the coverages, Holm-adjusted p values and rank-biserial correlations, not the counts. The counts apply the rules of Section 7 to stored values; no claim, verdict or decision changes. Same scope as the 2026-12-06 row 3: the five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged, and every existing registry entry keeps its ID and value. |
| 2026-12-09 | Values provided only as result files on request (`outputs/d2eval_fresh/`), not printed in the main text or the supplement: for each paired comparison, the Hodges–Lehmann estimate with its confidence interval, the unadjusted p value, the median error of each of the two models, the median paired difference and its ratio to the median error of the second-named model; for each model, the RMSE and the relative L2 error without variance normalization; for the joint max-score, the share of samples in which each field attains the maximum; for j̃, the number of repartitions in which the PDE-weighted and the sup-norm band cover the same test samples; the subgroup sizes and the coverage of every subgroup tercile; and the values of each repartition and draw. The main text and the supplement (Section S8, Table S10) report the remaining outputs. | Section 6 ("Reporting") states that every output appears in the main text or the supplement. The outputs listed are provided unchanged as result files on request, so none is withheld. The five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged. |
| 2026-12-09 | `scripts/d2_numbers_registry.py` gained display entries that the revised text quotes, for the development and the fresh (`FRESH.`) outputs. Lookups: `ACC.<model>.test.eta.relL2var.f5` and `DEF.<model>.n960.test.eta.relL2var.f5` (five-decimal display of the HERO-NO and FNO η test errors, which coincide at four decimals); `CPN.{joint_bonferroni,joint_max}.<α>.hw.<field>` (the per-field elements of the stored joint half-widths). Derived, labelled "derived" with the formula and inputs in the entry: `CP.fno_res_vs_heronet.*.hw_ratio`, `CPS.heronet_vs_fno_res.test.<α>.joint_max.hw_ratio` and `CPT.fno_res_vs_heronet.*.hw_ratio` (ratios of stored half-widths of FNO-res and HERO-NO; few-shot per set and k, and their minimum and maximum over both α). Post hoc, labelled "post hoc": `CPT.fewshot.<set>.k100.<α>.margin_sd_posthoc` (distance of the C6(c) margin 1 − α − 0.01 below the nominal coverage (k + 1 − ℓ)/(k + 1), in s.d. of the 50-draw mean, and therefore an upper bound on the distance in the actual s.d., as for `shortfall_sd_posthoc`); `CPT.{fno,fno_res}.fewshot_margin.{<α>,total}.n_below_posthoc` (cells of FNO and FNO-res below the same margin on the C6(c) grid; C6(c) is stated for HERO-NO only); `CPT.heronet.c6c_expected.{<α>,total}.n_below_posthoc` (expected number of the 72 C6(c) cells below the margin under exact split-conformal validity: the Beta-binomial law of one draw as for `mean_sd_posthoc`, the K draws treated as independent although they split the same samples, the exact law of their sum by convolution; computed from the stored n_test and n_rep by `paper/drafts/r2_evidence/sr4_c6c_expected/c6c_expected.py`, output `c6c_expected.json`). | The revised text quotes these values. Same scope as the 2026-12-06 row 3: the five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged, and every existing registry entry keeps its ID and value. The post-hoc values are context only: no claim, verdict or decision depends on them. |
| 2026-12-09 | Post hoc, labelled "post hoc" in the registry: the learned factors K = (K_D, K_σ, K_i) of the development correct-prior HERO-NO (`heronet`, seeds 0–4), which were not logged during training, were computed afterwards from its frozen checkpoints by `paper/drafts/r2_evidence/sr20_kfactors/recover_k.py` (output `k_factors.json`). The script repeats the K logging block of `scripts/d2_train.py` (mean over the 320 samples of the development 64² test split) and aggregates with the unchanged `k_stats` and `misprior_k_ratios` of `scripts/d2_ablations.py`; on the 25 checkpoints whose K was logged it reproduces every logged value exactly, and the recovered values are written only after that check passes. `scripts/d2_numbers_registry.py` gained the lookups `ABL.heronet.K.{D_eff,sigma,i_star}` (seed mean ± s.d.) and `ABL.misprior_ratio.heronet__misprior.{mean,sd,rel_dev_pct,z,p}` (seed-paired ratio of the misspecified-prior to the correct-prior K_D, its deviation from 1/κ_D and the paired t test, as for the two reduced pairs) from that file. | The development tables listed these factors as not logged, and the full-model ratio was missing. The checkpoints match the freeze manifest and are unchanged. The five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged, and every existing registry entry keeps its ID and value. No claim, verdict or decision depends on these values. |
| 2026-12-10 | `scripts/d2_numbers_registry.py` gained derived display entries that the revised text quotes, for the development and the fresh (`FRESH.`) outputs, labelled "derived" with the formula and inputs in the entry. `CP.models.{<α>,total}.{n_cells,max_shortfall,max_abs_dev}`: over every base model and score of `cp_models_<α>.json` (sup-norm per field and joint max-score; 36 cells per α), the number of cells, the largest shortfall 1 − α − coverage and the largest |coverage − (1 − α)| of the repartition-mean coverage; `total` combines both α. `CPS.{heronet,fno_res}.<OOD set>.<α>.joint_max.se_binom`: √(c(1 − c)/n), the binomial standard error of the coverage c of the fixed 64² calibrator on the n samples of one set (one split), and `CPS.heronet_fno_res.ood.<α>.joint_max.se_binom_{min,max}`, their minimum and maximum. | The revised text quotes these values. Same scope as the 2026-12-06 row 3: the five analysis scripts, `src/hero_no/d2eval/` and `outputs/d2eval*` are unchanged, and every existing registry entry keeps its ID and value. No claim, verdict or decision depends on them. |
