# 3DIsodepthModel

3D Isodepth: Theory, identifiability, applicability, and adaptive modeling of gene expression topography in three-dimensional spatial transcriptomics.

**Does the spacing between tissue sections help predict gene expression?**

A paired comparison of physical Z and equally spaced section ranks under nonuniform sampling in mouse brain MERFISH data.

[中文说明与结果](docs/README.zh-CN.md) · [Methods](docs/methods.md) · [Atlas sources and terms](data/README.md) · [Fold scores](reference/folds.csv) · [Reproducibility checks](docs/validation.md)

The experiment holds out one interior section at a time. Both models receive identical XY coordinates and use the same single-depth network, training cells, seeds and count model. **M3** uses the published section positions. **M2** uses the retained sections’ ranks, equally spaced across the same range. The per-cell total count over the 500-gene panel is supplied as an offset at prediction time.

## Main result

Lower pooled Poisson deviance per molecule (D/N) is better. Gain is 100 × (1 − M3 / M2). Each row summarizes a separate dataset.

| Dataset | Retained cells | Test cells | M2 | M3 | Gain | M3 wins | Gain with bilateral XY coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| DG | 6,217 | 5,820 | 2.4948 | **2.2692** | **9.05%** | 4/5 | 4.07% |
| VISC A (D7) | 1,860 | 1,030 | 1.9494 | **1.7366** | **10.91%** | 2/3 | 11.76% |
| VISC B (D8) | 2,342 | 1,437 | 2.2206 | **2.1587** | **2.79%** | 3/3 | 2.81% |

M3 won 9 of 11 paired folds. M2 won at DG 6.8 mm and VISC A 8.0 mm. DG and VISC A share an animal. VISC B uses estimated Z positions. The 11 folds are dependent and cover **two animals**. These findings describe interpolation with this pipeline and these selected sections. They do not establish an advantage across all animals, architectures or sampling schemes.

The gain depends on the test section. Removing DG 7.2 mm reduces the DG gain to 2.09%. Removing VISC A 7.8 mm reduces its gain to 1.76%. All three pooled gains stay positive after removing any one fold within the respective dataset. See [influence analysis](reference/influence.csv).

## Reproduce

Use Linux x86-64, Python 3.12 and CPU PyTorch. All three input snapshots, the 22 fitted checkpoints and historical fold scores are included. No cloud account, compiler, GPU or external training archive is required.

```bash
git clone https://github.com/oc914768-cmyk/3DIsodepthModel.git
cd 3DIsodepthModel
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py verify
python run.py score --out runs/rescore
```

`verify` checks the input and reference hashes, split identities and coverage denominators. `score` makes new predictions from the included weights and checks all 22 results against the archived scores. A successful full run ends with `Reference check passed for 22 model-fold pairs.`

### Train from scratch

```bash
# One pair for an installation check
python run.py train --case D7_slice_0 --out runs/example --export

# All 11 paired folds. Reduce workers on smaller machines.
python run.py train --workers 4 --out runs/refit

# Reload the new weights and calculate sensitivity tables
python run.py score --weights runs/refit --out runs/refit-check
python tools/audit.py --scores runs/refit/folds.csv --out runs/audit
python -m unittest discover -s tests -v
```

Use a fresh output directory each time. Each training run writes per-fold feature fits, training curves, network and Poisson coefficients, environment details, fold scores and pooled results. Add `--export` during training for cell-level depths, predicted counts, deviances and coverage masks. For the optional upstream reconstruction from the full public atlas, see [data preparation](data/README.md).

## Repository guide

| Path | Contents |
|---|---|
| [data](data/) | Original regional panels before nonuniform selection, cell metadata, panel mask and atlas manifest |
| [src/design.py](src/design.py) | Frozen sampling, fold definitions, encodings and bilateral XY mask |
| [src/network.py](src/network.py) | Training-only GLM-PCA, single-depth encoder and decoder, restart selection |
| [src/segments.py](src/segments.py) | Dynamic programming and piecewise Poisson regression |
| [src/experiment.py](src/experiment.py) | Paired fitting, checkpoint export, inference and deviance |
| [src/metrics.py](src/metrics.py) | Paired validation and pooling |
| [reference](reference/) | Original scores, derived tables, reproducible refit checkpoints and loss curves |
| [tools](tools/) | Atlas reconstruction, stratified sampling and influence analysis |
| [tests](tests/) | Automated checks including all 22 checkpoint scores |

This is a research reproduction of a GASTON-inspired model. The sampling design and matched control are the focus. Please cite the [original methods and datasets](docs/methods.md#references) when reporting results. The data have separate source licenses, including a noncommercial restriction on DG and VISC A. See [data terms](data/README.md).

## License

The [Apache License 2.0](LICENSE) covers the project code. The [atlas data terms](data/README.md) apply separately to the supplied data.
