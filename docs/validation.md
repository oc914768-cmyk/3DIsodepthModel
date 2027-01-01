# Reproducibility record

The goal is to reproduce the archived **interior-section M2 versus M3 comparison** (`old_Equal` versus `old_M3` in the [full benchmark](../benchmark/README.md), not the end-to-end One-hot model named `M2` there). Training is independent of historical scores. The runner uses the archived split manifest to reject a wrong sample, then compares predictions with the archived scores after fitting. Numerical disagreement raises an error. Results are written before numerical comparison so differences can be inspected.

## Checks performed

| Check | Outcome |
|---|---|
| Earlier regional inputs | All three original CSV files and three NPZ files matched the earlier DG and cross-region archives by SHA-256 before CSV compression. |
| Independent extraction | All nine public source objects passed size and MD5 checks. Reconstructing the data from these files reproduced 24,894 DG, 3,000 D7 and 3,000 D8 cells. IDs, gene order, symbols and count matrices matched exactly. Metadata passed comparison at 1e−13 relative and absolute tolerance. |
| Fold identity | 11 of 11 held-out ID hashes matched the archived manifest. Training and test sections are disjoint. |
| Historical implementation | Refit all 22 model-fold pairs using the original PyTorch/ATen CPU routine with fresh GLM-PCA fits. Fold D, N, D/N, normalized D/N, clip counts and covered totals matched the recorded values. |
| Standalone implementation | Refit all 22 pairs with the distributed Python implementation. The shared checkpoint arrays matched the historical implementation refit, including the neural weights, cuts and regression coefficients. All 6,666 sampled training MSEs agreed. |
| Reload and score | Both sets of refitted checkpoints separately recovered all 22 original fold scores. Single-pair CLI training with prediction export also passed on D7 fold 0. |
| Automated checks | Run `python -m unittest discover -s tests -v` for paired splits, input geometry, sampling, deviance, segmentation, coverage and checkpoint regression tests. |

The public checkpoints are from the historical routine **refit**. The original workbook supplied numerical reference values. No original weights were assumed to exist for this particular nonuniform run. The standalone implementation removes unrelated tasks, the compiled acceleration layer, and an unused projection of one training row. It leaves the fitted objectives unchanged.

## Reference environment

Linux x86-64, AVX512 CPU capability, Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. Reconstruction used h5py 3.15.1. Operators use one thread per process. Independent folds may run in parallel. The validation refits used six processes.

The runner requires exact cell counts, test panel totals, clip counts and mask sizes. For deviance values it uses relative tolerance 1e−8 and absolute tolerance 1e−10. Processor and BLAS differences may affect floating-point updates and checkpoint selection. If a refit differs, first compare `environment.json`, run the supplied checkpoint scores and check the earliest divergent training MSE. Keep the failing run for diagnosis. Avoid changing seeds to match the table. Run with standard Python assertions enabled.

## Historical identifiers

The following SHA-256 values identify the source records for audit. The minimal study can be run without obtaining any of these mixed-experiment archives.

| Object | SHA-256 |
|---|---|
| Nonuniform sampling workbook | `c587c08388d6fb4a24c25767cacd1e03fd1b1f2e61327021499c70bb284cedd2` |
| Nonuniform sampling driver | `822418e5bc04d4052118c158a3cdad5ba5236eba36bf30c25811a017944d680d` |
| Paired experiment archive | `004a20c1a541e23f5be3eddb967d650b30040dbb40b66057d6f96fe0cf21147c` |
| Week 2 numerical core | `896ad56c0f7b8b78b1162561b15714571902900feb7d9091687aa116b15c8d1e` |

[SHA256SUMS](../SHA256SUMS) covers the distributed input and reference files. Git commits identify code revisions.
