# HERO-NO

Simulation data, neural operators and split-conformal evaluation for two-layer porous anodes in solid oxide fuel cells.

**Paper** · Guanze Li, Xiaobo Liu and Meng Guo. [A physics-prior residual neural operator with grid-level conformal coverage for porous-electrode multiphysics fields: Verification and reliability](https://doi.org/10.1016/j.rineng.2026.114926). *Results in Engineering* 33 (2027), 114926.

## Start here

- [Independent evaluation](reference/d2eval_fresh/main_table.json) · [Coverage](reference/d2eval_fresh/coverage_notions_a05.json) · [Paired tests](reference/d2eval_fresh/significance.json)
- [Evaluation protocol and amendments](paper/drafts/r2_fresh_protocol.md) · [Frozen model hashes](outputs/d2eval/r2_freeze_manifest.json)

Clone this repository with Git. The fresh evaluation checks that its freeze manifest is committed and unchanged. Use Python 3.11 and run commands from the repository root.

```bash
conda env create -f release/environment_d2.yml
conda activate hero-d2
python -m pip install -e . --no-deps
python -m pytest tests/d2eval/test_cp.py tests/d2/test_sampling.py
```

The optional independent finite-element checks require a separate Linux environment with DOLFINx >= 0.8. The main solver uses SciPy. The environment file includes the CUDA 12.1 wheel index. CPU inference uses the same checkpoints.

## Data and model weights

Download the 20 assets listed in [the asset manifest](release/SHA256SUMS_assets.txt) from the v1.0.0 GitHub Release into a single folder. With GitHub CLI in a clone, run the following commands. Allow about 17 GiB for the download and installation, plus space for generated predictions.

```bash
gh release download v1.0.0 --dir ../assets
python release/install.py ../assets
python release/check_release.py
```

The installer verifies SHA-256 hashes, joins the three parts of d2_id.h5, restores 17 files in ../data/d2 and installs 40 checkpoints plus run metadata under outputs/d2nn. Existing files are checked before reuse. If a transfer is interrupted, inspect any .partial file before retrying.

| Simulation set | Development | Independent evaluation |
|---|---:|---:|
| In distribution | 1,760 | 640 |
| Support microstructure shift | 198 of 200 converged | 200 |
| Kinetic temperature shift | 200 | 200 |
| Rib geometry shift | 200 | 200 |

The development split has 960 training, 160 validation, 320 calibration and 320 test samples. The fresh split has 320 calibration and 320 test samples. The three shifted sets in each phase are separate files. HDF5 indices are zero-based within each file. Exclude development support-shift indices 39 and 147 using res256/native/converged.

These are numerical simulations. The targets x_s, eta and jt are hydrogen mole fraction, overpotential and normalized current. The res64/labels and res128/labels groups contain cell averages of the fine solution. The native groups contain independent solves. The spectral group is available in the development files. Seeds and generation settings are in scalars and scripts/d2_generate.py. Coverage refers to the evaluated grid under the specified sampling assumptions.

## Reproduce the independent evaluation

Run inference once in a clean clone after installing the assets. The main table uses five seeds per learned model and a deterministic prior. The fresh evaluation uses CPU inference at both resolutions. Development GPU predictions at 128 x 128 are unsuitable for reporting because the inverse FFT differed across backends.

```bash
python scripts/d2_predict_fresh.py --device cpu
python scripts/d2_collect.py --profile fresh --runs r2
python scripts/d2_significance.py --profile fresh --runs r2
python scripts/d2_predict.py --run heronet --split val --res 64 --device cpu
python scripts/d2_conformal.py --profile fresh --runs r2
python scripts/d2_conformal_target.py --profile fresh --runs r2
python scripts/d2_subgroups.py --profile fresh --runs r2
```

Compare outputs/d2eval_fresh with reference/d2eval_fresh. Reference JSON files preserve reported metrics. Local machine paths were removed. Historical commit IDs refer to the original development repository. The freeze manifest includes additional ablations whose weights are outside the main-model archive. The original prediction arrays, internal drafting files and historical Git objects are excluded.

For a separate training run, use `python scripts/d2_train.py --model heronet --seed 0 --epochs 150 --out ../new-runs`. Training configurations are recorded in the run summaries. Full retraining can differ with hardware and libraries. Use scripts/d2_generate.py with a separate output directory for new simulations.

## Attribution

Code is distributed under the [MIT license](LICENSE). The simulation dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute the dataset to Guanze Li, Xiaobo Liu and Meng Guo, credit the article above, link to the license and indicate any changes.
