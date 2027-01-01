# 3DIsodepthModel

本项目研究三维空间转录组中的 Isodepth（等深度坐标），关注其理论基础、可识别性、适用边界与自适应建模。

This project studies the theory, identifiability, and applicability of 3D isodepth and its use in adaptive models of spatial gene expression.

[中文详解 / Chinese guide](docs/README.zh-CN.md) · [实验方法 / Methods](docs/methods.md) · [数据来源 / Data sources](data/README.md) · [逐折结果 / Fold scores](reference/folds.csv) · [复现核验 / Validation](docs/validation.md)

## 完整实验 / Full benchmark

[结果解读 / Findings](benchmark/RESULTS.md) · [指标与复现差异 / Metrics and refit differences](benchmark/METRICS.md) · [完整训练与复现 / Training and reproduction](benchmark/README.md) · [划分与物理位置 / Designs](benchmark/design.csv) · [逐种子记录 / Seed records](benchmark/results/seeds.csv) · [逐折 / Folds](benchmark/results/folds.csv) · [汇总 / Summary](benchmark/results/summary.csv) · [配对比较 / Comparisons](benchmark/results/comparisons.csv)

两种采样共 63 个划分，覆盖整片留出、片内随机留出约 20%、XY 分块和全量拟合。原采样 622 条、非均匀采样 660 条模型与种子记录。全量拟合仅用于诊断。原采样的 DG 无 XY 分块。

Two sampling designs cover 63 splits with 622 original and 660 uneven model and seed records. Tasks include section interpolation, within-section 20% holdout, XY blocks and a diagnostic in-sample fit. Original DG has no XY task.

| 模型 / Model | 分阶段 / Two-stage | 端到端 / End-to-end | 输入 / Input |
|---|---|---|---|
| M0 | `old_M0` | — | 仅 XY / XY only |
| M2 One-hot | `old_M2` | `M2` | 匿名切片身份 / Section identity |
| M2 Shuffle | `old_Shuffle` | `Shuffle` | 一致地重排身份列 / Permuted identity columns |
| M2 Ordinal | `old_Ordinal` | `Ordinal` | 连续序号 / Ranks 1…K |
| M2 Equal | `old_Equal` | — | 同跨度等距序号 / Matched-range ranks |
| M2 ZPerm | `old_ZPerm` | `ZPerm` | 置换 Z，仅已见片 / Permuted Z, seen sections only |
| M3 | `old_M3` | — | 发布方 Z / Published Z |
| S1 | — | `S1` | 发布方间距与低频约束 / Published spacing with a low-frequency constraint |

### 非均匀采样整片留出 / Uneven sampling, held-out sections

Poisson D/N 越低越好。粗体标出各数据集全部适用模型中的最低误差。各模型均使用实测面板总计数。

Lower Poisson D/N is better. Bold denotes the lowest value among all eligible models. The measured panel total is available at inference.

| 数据集 / Dataset | M0 | M2 One-hot 端到端 / E2E | M2 Equal | M3 | S1 | S1 相对 M3 降幅 / S1 gain over M3 |
|---|---:|---:|---:|---:|---:|---:|
| DG | **1.7580** | 2.1060 | 2.4948 | 2.2692 | 1.7758 | +21.74% |
| VISC A | **1.6297** | 1.7024 | 1.9494 | 1.7366 | 1.6407 | +5.52% |
| VISC B | 2.1946 | 2.4490 | 2.2206 | **2.1587** | 2.1752 | −0.76% |

**M3 对 M2 Equal 赢 9/11 折，S1 对 M3 赢 6/11 折。** 前一项控制第三维以外的因素。后一项同时改变训练目标、网络和 Z 约束，不能单独估计低频项的贡献。

**M3 wins 9/11 against M2 Equal. S1 wins 6/11 against M3.** The first comparison isolates third-coordinate encoding. The second also changes the objective and architecture, so it cannot identify the effect of the low-frequency term alone.

运行 `python -m benchmark.report` 核验历史表，或运行 `python -m benchmark.report --out runs/tables` 重新汇总。

Run `python -m benchmark.report` to verify the historical tables or `python -m benchmark.report --out runs/tables` to regenerate them.

### 完整模型快速复现 / Reproduce all models

按[环境说明](benchmark/README.md)安装依赖后，在仓库根目录运行。默认重算两套采样的全部记录。下文的 `run.py` 只用于间距专项实验。

After [installing the dependencies](benchmark/README.md), run these commands at the repository root. Replay covers both sampling designs. The older `run.py` entry point below is specific to the matched spacing comparison.

```bash
python -m benchmark verify
python -m benchmark replay --workers 2 --out runs/full-replay
python -m benchmark train --sampling uneven --case D7_slice_0 --model S1 --out runs/example-s1
```

## 间距专项实验 / Matched spacing experiment

以下章节和 `reference/` 中的 M2 均指 `old_Equal`。完整表的 `M2` 表示端到端 One-hot。

In the following comparison and `reference/`, M2 denotes `old_Equal`. In the full tables, `M2` denotes count One-hot.

### 研究问题 / Research question

**已知切片顺序后，实际片间距还能提高基因表达预测的准确性吗？**

**Does section spacing improve gene expression prediction beyond what section order alone provides?**

我们从小鼠脑 MERFISH 数据中选取间距不均匀的切片，每次留出一张内部切片。两个模型使用相同的 XY 坐标、训练细胞、单轴网络、随机种子和计数模型，唯一区别是第三维坐标的编码方式。

We selected unevenly spaced sections from mouse brain MERFISH data and held out one interior section at a time. Both models share the same XY coordinates, training cells, single-depth network, seeds and count model. Only the third coordinate differs.

| 模型 / Model | 第三维输入 | Third coordinate |
|---|---|---|
| **M2** | 将保留切片按顺序等距排列，总跨度与 M3 相同 | Equally spaced ranks over the same range as M3 |
| **M3** | 使用数据发布方提供的 Z 坐标，保留片间距差异 | Published Z positions that preserve differences in spacing |

预测时，两个模型都使用每个测试细胞在 500 个基因上的实测总计数作为偏置项。

At prediction time, both models use the observed total count across the 500-gene panel for each test cell as an exposure offset.

### 间距对照结果 / Spacing results

**M3 在 11 个配对折中赢了 9 折，三个数据集的合并误差均下降。** M2 在 DG 6.8 mm 和 VISC A 8.0 mm 两折表现更好。

**M3 won 9 of 11 paired folds and reduced pooled error in all three datasets.** M2 performed better at DG 6.8 mm and VISC A 8.0 mm.

| 数据集<br>Dataset | 保留细胞<br>Retained | 测试细胞<br>Tested | M2<br>D/N | M3<br>D/N | 误差降幅<br>Gain | M3 胜折<br>Wins | 双侧覆盖子集降幅<br>Gain with bilateral XY coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| DG | 6,217 | 5,820 | 2.4948 | **2.2692** | **9.05%** | 4/5 | 4.07% |
| VISC A (D7) | 1,860 | 1,030 | 1.9494 | **1.7366** | **10.91%** | 2/3 | 11.76% |
| VISC B (D8) | 2,342 | 1,437 | 2.2206 | **2.1587** | **2.79%** | 3/3 | 2.81% |

每组分别汇总各折的 Poisson 偏差 D 和实测分子数 N，D/N 越低越好。降幅为 100 × (1 − M3 / M2)。最后一列只统计在前后相邻训练片上都有良好 XY 覆盖的测试细胞。

Within each dataset, we divide total Poisson deviance D by the total observed molecule count N across folds. Lower D/N is better. Gain is 100 × (1 − M3 / M2). The last column includes only test cells with good XY coverage on both flanking training sections.

### 结果如何解读 / Interpretation

**单折影响。** 在各组中逐次去掉任意一折，剩余切片的合并降幅仍为正。去掉 DG 7.2 mm 后，降幅从 9.05% 降至 2.09%。去掉 VISC A 7.8 mm 后，降幅从 10.91% 降至 1.76%。[查看单折影响分析](reference/influence.csv)

**Fold influence.** Pooled gains remained positive after removing any one fold per dataset. Omitting DG 7.2 mm reduced the gain from 9.05% to 2.09%. Omitting VISC A 7.8 mm reduced it from 10.91% to 1.76%. [View the influence analysis](reference/influence.csv)

**适用范围。** 三组数据来自两只小鼠，DG 和 VISC A 来自同一只。VISC B 使用估计的 Z 坐标。各折共享训练细胞，不能视为独立样本。上述结果仅支持本模型在所选切片上的插值表现，推广到其他动物、模型或采样方式仍需验证。

**Scope.** The three datasets cover two mice. DG and VISC A share one animal, and VISC B uses estimated Z positions. Folds share training cells and are statistically dependent. These findings apply to interpolation with this pipeline and section selection. Generalization to other animals, architectures or sampling schemes remains untested.

<a name="reproduce"></a>

### 复现间距实验 / Reproduce the spacing comparison

推荐使用 Linux x86-64、Python 3.12 和 CPU 版 PyTorch。间距专项实验使用三组输入数据、22 份模型权重和原始逐折评分，无需 GPU、编译器、云盘账号或额外实验存档。

Use Linux x86-64, Python 3.12 and CPU PyTorch. The spacing comparison uses three input datasets, 22 checkpoints and the original fold scores. No GPU, compiler, cloud account or external training archive is required.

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

`verify` 检查文件校验值、留出细胞和覆盖子集的计数。`score` 加载仓库中的权重，重新预测并与原始评分逐项核对。全部通过后，终端会显示下方提示。

`verify` checks file hashes, held-out cell identities and coverage denominators. `score` generates predictions from the included checkpoints and compares them with the archived scores. A successful full run ends with the following message.

```text
Reference check passed for 22 model-fold pairs.
```

### 从头训练 / Train from scratch

```bash
# 先跑一折检查环境 / Test the installation on one paired fold
python run.py train --case D7_slice_0 --out runs/example --export

# 重训全部 11 折，内存不足时调低并行数 / Train all 11 folds with fewer workers if memory is limited
python run.py train --workers 4 --out runs/refit

# 重新评分、分析单折影响并运行测试 / Rescore, check fold influence and run tests
python run.py score --weights runs/refit --out runs/refit-check
python tools/audit.py --scores runs/refit/folds.csv --out runs/audit
python -m unittest discover -s tests -v
```

每次运行请指定新的输出目录。训练会保存每折的特征拟合结果、训练曲线、网络权重、Poisson 回归系数、环境信息、逐折分数和合并结果。加入 `--export` 可导出逐细胞深度、预测计数、偏差和覆盖掩码。若需从公共图谱重新提取数据，请参阅[数据准备说明](data/README.md)。

Use a fresh output directory for each run. Training saves per-fold feature fits, learning curves, network weights, Poisson coefficients, environment details, fold scores and pooled results. Add `--export` to save cell-level depths, predicted counts, deviances and coverage masks. See [data preparation](data/README.md) to rebuild the inputs from the public atlas.

## 仓库结构 / Repository guide

| 路径 / Path | 内容 | Contents |
|---|---|---|
| [benchmark](benchmark/) | M0、M2、M3、S1 的完整实验、参数与结果 | Full M0, M2, M3 and S1 experiments, parameters and scores |
| [data](data/) | 抽片前的区域数据、细胞信息、基因筛选表与图谱清单 | Regional inputs before section selection, cell metadata, panel mask and atlas manifest |
| [src/design.py](src/design.py) | 切片筛选、留出划分、坐标编码和双侧覆盖判断 | Section selection, folds, coordinate encoding and bilateral XY coverage |
| [src/network.py](src/network.py) | 训练集 GLM-PCA、单轴编码器与解码器、重启选优 | Training-only GLM-PCA, single-depth encoder and decoder, restart selection |
| [src/segments.py](src/segments.py) | 动态规划分段与分段 Poisson 回归 | Dynamic programming and piecewise Poisson regression |
| [src/experiment.py](src/experiment.py) | 配对训练、权重导出、推理与偏差计算 | Paired training, checkpoint export, inference and deviance |
| [src/metrics.py](src/metrics.py) | 配对校验和跨折汇总 | Paired validation and pooling across folds |
| [reference](reference/) | 原始评分、分析表、复跑权重和损失曲线 | Archived scores, derived tables, refitted checkpoints and loss curves |
| [tools](tools/) | 图谱数据重建、分层抽样与单折影响分析 | Atlas reconstruction, stratified sampling and fold influence analysis |
| [tests](tests/) | 自动化测试，覆盖旧版间距对照和扩展实验 | Tests for the matched pair and expanded benchmark |

## 引用与许可 / Citation and license

本实验借鉴 GASTON 的单轴建模方法，重点考察采样设计与同尺度对照。报告结果时，请引用[原始方法与数据集](docs/methods.md#references)。项目代码采用 [Apache 2.0 许可](LICENSE)。数据遵循[各来源的许可条款](data/README.md)，其中 DG 和 VISC A 仅限非商业使用。

This experiment adapts GASTON’s single-depth approach to study sampling and a matched-range control. Please cite the [original methods and datasets](docs/methods.md#references) when reporting results. The [Apache License 2.0](LICENSE) covers the code. The [source licenses](data/README.md) govern the data, including a noncommercial restriction on DG and VISC A.
