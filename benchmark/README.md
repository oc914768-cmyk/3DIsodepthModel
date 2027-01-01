# 3D Isodepth · M0 / M2 / M3 / S1

[结果解读 / Findings](RESULTS.md) · [指标与复现差异 / Metrics and refit differences](METRICS.md)

[项目首页 / Home](../README.md) · [数据与许可 / Data](../data/README.md) · [原始记录 / Seed records](results/seeds.csv) · [逐折 / Folds](results/folds.csv) · [汇总 / Summary](results/summary.csv) · [配对比较 / Paired comparisons](results/comparisons.csv)

## 1. 运行 / Reproduction

从仓库根目录运行。建议 Linux x86-64、Python 3.12、CPU 版 PyTorch 2.8.0，每个进程一个计算线程。仓库已包含输入、划分及训练特征。每次指定一个新的输出目录。

Run from the repository root on Linux x86-64 with Python 3.12 and PyTorch 2.8.0 CPU, one numerical thread per process. Inputs, masks and training features are bundled. Use a new output directory for each run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 核验全部数据、划分与权重目录 / Verify all inputs, splits and checkpoint entries
python -m benchmark verify
python -m unittest discover -s tests -v

# 核对原表，重建汇总 / Check reference and rebuild tables
python -m benchmark.report
python -m benchmark.report --out runs/tables

# 非均匀采样，导出一折所有预测 / Export one uneven held-out section
python -m benchmark replay --sampling uneven --case D7_slice_0 --export --out runs/example

# 两种采样分别从权重重算 / Replay both sampling designs separately
python -m benchmark replay --sampling uneven --workers 2 --out runs/uneven
python -m benchmark replay --sampling original --workers 2 --out runs/original

# 从原始计数训练 S1，再加载本次输出复核 / Train S1 and check that run
python -m benchmark train --sampling uneven --case D7_slice_0 --model S1 --out runs/s1
python -m benchmark replay --sampling uneven --case D7_slice_0 --model S1 --weights runs/s1 --out runs/s1-check

# 使用原训练特征和可选 ATen 实现，需 g++ / Optional ATen build with g++ and frozen factors
python -m benchmark train --sampling original --case DG_slice_0 --model old_M0 old_M2 old_Shuffle old_Ordinal old_Equal old_M3 --aten --frozen-features --out runs/legacy

# 从头重训全部模型 / Refit all models from counts
python -m benchmark train --workers 2 --out runs/refit
```

`--sampling` 选 `original` 或 `uneven`，与 [case](design.csv) 一起指定。同名折在两种采样下可能留出不同的物理位置。`--model` 接受下表的标识，默认运行所有适用模型。未加 `--aten` 时使用 Python 训练，无需编译器。训练保留模型、曲线、评分、与历史表的差值及环境记录。`--export` 导出原始行号、500 基因期望计数、深度及逐细胞偏差，完整导出需要较大空间。

Choose `original` or `uneven` with `--sampling` alongside the [case](design.csv). Equal case names can refer to different positions across sampling designs. Pass exact model IDs to `--model` or omit it to run all eligible jobs. The default trainer runs without a compiler. Training saves weights, histories, scores, differences from archived scores and software versions. Optional exports contain source indices, expected counts in panel order, depth and per-cell deviance. Full exports require substantial disk space.

## 2. 文件 / Files

| 路径 / Path | 内容 / Contents |
|---|---|
| [data](../data/) | 三组计数、基因顺序、坐标、图谱注释及上游来源 / Counts, panel order, coordinates, annotations and sources |
| [design.csv](design.csv) · [splits.npz](splits.npz) | 63 个划分、物理位置、训练及测试行号与哈希，行号从零开始 / 63 designs with Z, hashes and zero-based rows into unfiltered inputs |
| [design.py](design.py) · [original_xy_permutations.csv](original_xy_permutations.csv) | 掩码重建、输入编码、原始 VISC XY 折既有的 Z 置换 / Mask reconstruction, encodings and original VISC XY permutations |
| [models.py](models.py) · [src](../src/) | 端到端网络及共享分阶段模型 / End-to-end networks and shared two-stage models |
| [accel.py](accel.py) · [fast.cpp](fast.cpp) | 原实验 CPU 加速代码，编译至新输出目录 / Optional historical CPU backend built in the new run directory |
| [features](features/) | 每折仅用训练集拟合的因子、基因排列和曲线 / Train-only factors, gene ordering and objective history |
| [checkpoints](checkpoints/) | 每个划分一个数值 NPZ，以 `model/seed/field` 索引，含网络参数、曲线及适用的断点和回归系数 / Numeric NPZ per split with weights, curves and applicable cuts and regression parameters |
| [score.py](score.py) · [geometry.py](geometry.py) | 表达评分与训练后的结构诊断 / Expression scoring and post-fit spatial diagnostics |
| [report.py](report.py) · [results](results/) | 种子、折、汇总与配对比较 / Seed observations, folds, pooled results and paired comparisons |

所有 NPZ 以 `allow_pickle=False` 读取。原采样使用历史权重，非均匀采样使用原脚本重训的权重。权重用于推理，不含中途续训所需的优化器动量。历史分数独立留存。重训结果可能因 CPU 运算、软件版本和浮点精度而变化。

Load all NPZs with `allow_pickle=False`. Original sampling uses archived weights. Uneven sampling uses weights regenerated with the archived protocol. Checkpoints contain inference parameters and histories. Resuming an intermediate optimization step would require additional Adam state. Historical measurements are preserved separately. CPU kernels, library versions and floating-point differences can change refit scores.

## 3. 采样与划分 / Sampling and splits

| 数据集 / Dataset | 片数 / Sections | 保留下标，从 0 开始 / Retained indices | 序号与 Z 的 Pearson r / Rank–Z Pearson r |
|---|---:|---|---:|
| DG | 16 → 7 | 0, 10, 11, 12, 13, 14, 15 | 0.9986 → 0.8520 |
| VISC A (D7) | 7 → 5 | 0, 3, 4, 5, 6 | 0.9948 → 0.9363 |
| VISC B (D8) | 7 → 5 | 0, 3, 4, 5, 6 | 0.9962 → 0.9539 |

删片后保留原始坐标和计数，切片序号从头连续重编。r 每片一个点。DG 与 D7 同鼠，D8 使用发布方估计位置。删片同时改变样本量和测试目标，不宜把两种采样胜率之差解释为因果效应。

Coordinates and counts remain unchanged. Reassign consecutive ranks after selection. Each section contributes one point to r. DG and D7 share an animal. D8 uses estimated positions. Selection changes sample size and target sections, so comparing win rates across designs cannot identify a causal effect of sampling.

| 场景 / Task | 原采样 / Original | 非均匀 / Uneven | 定义 / Definition |
|---|---:|---:|---|
| `slice` | 15 | 11 | 整片留出，训练片在两侧 / Interpolate an interior section |
| `xy` | 10 | 15 | 6×6 网格内留出内部块 / Hold out interior blocks in a 6×6 grid |
| `cell20` | 3 | 3 | 各片随机留出约 20% 细胞 / Randomly hold out about 20% per section |
| `fit` | 3 | 3 | 全量拟合，仅供诊断 / In-sample diagnostic only |

原始 DG 整片测试选 4.6、6.2、6.6、7.2、7.8 mm，原始 VISC 和非均匀三组遍历内部切片。原始 DG 无 XY 实验。非均匀 VISC 的 XY 掩码取原掩码与保留行交集。非均匀 DG 重建网格，训练细胞至少 100、测试细胞至少 30、训练坐标满秩，取前五个有效种子。片内抽样与 DG 网格的主种子为 20261229，XY 测试块可以重叠。

Original DG targets are 4.6, 6.2, 6.6, 7.2 and 7.8 mm. Original VISC and all uneven designs traverse interior sections. Original DG has no XY run. Uneven VISC intersects original XY masks with retained rows. Uneven DG rebuilds the grid, taking the first five valid seeds with at least 100 train and 30 test cells and full-rank training coordinates. The master seed is 20261229 for cell20 and DG grids. XY test regions can overlap.

## 4. 模型与训练 / Models and training

| 分阶段 / Two-stage | 端到端 / Count | 设计 / Encoding |
|---|---|---|
| `old_M0` | — | XY，第三列固定为零 / XY with a zero third column |
| `old_M2` | `M2` | 仅用训练片构建 One-hot 词表 / Training-section vocabulary |
| `old_Shuffle` | `Shuffle` | 一致地置换 One-hot 列，保留身份 / Consistent column permutation preserves identity |
| `old_Ordinal` | `Ordinal` | 序号 1 到 K / Ranks 1 to K |
| `old_Equal` | — | 序号映射到 M3 的 Z 范围 / Equally spaced over M3's Z range |
| `old_ZPerm` | `ZPerm` | 无固定点的 Z 置换，只评已见片 / Deranged positions on seen sections only |
| `old_M3` | — | 使用发布位置 / Released section positions |
| — | `S1` | 一个等深度，Z 仅用常数和第一余弦项 / One depth with a constant and first Z cosine |

**分阶段。** 每折按训练集归一后对数计数方差降序排列全部 500 个基因，以面板总计数除以训练中位数作暴露量。GLM-PCA 取 6 维，Adam 学习率 0.03，L2 系数 0.01，200 轮。标准化训练因子后用 20–20–1 编码器和 20–20–6 解码器，隐藏层用 ReLU。Adam 学习率 0.001，批量 512，重启 3 次各 1,000 轮，种子为划分种子加 1009 × 重启号（从 0 开始）。按训练特征 MSE 选优。深度动态规划使用 200 个等宽区间、3 段、每段至少 30 个训练细胞。逐基因分段 Poisson 回归以原始 p < 0.10 选择斜率，仅用于拟合。

**Two-stage.** Order all 500 genes by variance of training log-normalized counts. Exposure is the panel total divided by its training median. Fit six GLM-PCA factors for 200 epochs with Adam at 0.03 and L2 coefficient 0.01. Standardize factors and train a 20–20–1 encoder and 20–20–6 decoder with ReLU hidden layers. Use Adam at 0.001, batches of 512 and three 1,000-epoch restarts with split seed + 1009 × zero-based restart index. Select on training feature MSE. Segment depth by dynamic programming with 200 equal-width bins, three segments and at least 30 training cells each. Retain per-gene Poisson slopes at unadjusted p < 0.10 for prediction.

分阶段坐标以训练极值中点居中，按三轴最大跨度的一半统一缩放。普通序号按 XY 最大跨度缩放 XY，序号保留 1…K。间距检验使用 `old_Equal` 和 `old_M3`。整片留出时未知身份向量全零，同时报告对训练身份预测期望取均值后再评分的敏感性分析。

Two-stage coordinates use training midranges and half the longest axis span. Raw ordinal controls scale XY by half the longest XY span and leave ranks at 1…K. Compare `old_Equal` with `old_M3` to test spacing. Unknown identities receive all-zero indicators. A sensitivity analysis averages expected counts over known identities before scoring.

**端到端。** 按训练集标准化 XY。S1 把 Z 映射到训练范围的 [0,1]，记为 u。XY 网络用两个 64 单元 SiLU 隐藏层输出 h₀ 和 h₁，深度为 d = h₀ + h₁ cos(πu)。其余端到端对照用输入网络直接输出一个深度。解码器为 1–32–500，带 SiLU、逐基因截距和 log-softmax。给定实测面板总量，损失为负计数加权对数比例之和除以 512 与训练细胞平均面板总量的乘积。种子 17、29、43，按种子加 300 有放回抽批，每批 512 个细胞，Adam 共 1,500 步，余弦学习率从 0.003 到 0.0003。保留最终参数。

**End-to-end.** Standardize XY on training cells. S1 maps Z to u in [0,1] using training extrema. Two 64-unit SiLU layers on XY produce h₀ and h₁, giving d = h₀ + h₁ cos(πu). Other count controls predict scalar depth directly. A 1–32–500 SiLU decoder, gene intercepts and log-softmax yield log proportions. Conditional on panel totals, minimize negative count-weighted log proportions divided by 512 times the mean training panel total. Seeds are 17, 29 and 43. Sample batches of 512 with replacement using seed + 300. Run Adam for 1,500 steps with cosine decay from 0.003 to 0.0003. Keep final weights.
