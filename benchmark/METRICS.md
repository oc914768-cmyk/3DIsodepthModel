# 评分字段与核验 / Scoring and validation

[方案 / Protocol](README.md) · [结果 / Findings](RESULTS.md) · [表达实现 / Expression](score.py) · [结构实现 / Anatomy](geometry.py)

## 计数预测 / Count prediction

令 y 为实测计数，μ 为拟合期望。求和覆盖测试细胞及面板基因，零计数的对数项取零。模型知道测试细胞的实测面板总计数，评测给定总量时的表达分配。分阶段回归逐基因独立拟合，预测总量可能偏离实测值。端到端模型使用归一化比例。

For observed gene count y and fitted mean μ, sum over test cells and panel genes. The logarithmic term is zero for y = 0. The models receive the measured panel total at prediction time. This evaluates allocation conditional on that total. Independently fitted gene regressions may miss the total. The count decoder produces normalized proportions.

$$
D = 2\sum_{i,g}\left[y_{ig}\log(y_{ig}/\mu_{ig})-y_{ig}+\mu_{ig}\right],\qquad N = \sum_{i,g}y_{ig}.
$$

| 字段 / Field | 中文 | English |
|---|---|---|
| `DN` | D/N，越小越好 | Poisson deviance per observed molecule, lower is better |
| `DN_comp` | 每个细胞的预测总量调至实测值后重算 | Deviance after rescaling each cell to its observed total |
| `avgID` | 对未见身份，遍历训练身份并平均期望计数后评分 | D/N after averaging expected counts over known identities |
| `outside` | 测试深度超出训练深度范围的比例 | Fraction outside the training depth range |
| `clips` | 分阶段对数期望截断到 [−30,30] 的次数 | Number of clipped log means in the two-stage model |
| `success_restarts` | 分阶段训练有效重启数，端到端记 0 | Valid two-stage restarts, coded 0 for count models |
| `scopes` | 本组每折均使用一个全局模型 | One joint model per split |
| `share` | 测试片位于两侧训练片区间内的相对位置 | Fraction of the flanking interval below the target |
| `support`, `covered_N`, `covered_D`, `Dcov` | 双侧覆盖细胞数、实测分子数、偏差及两者比值 | Bilaterally supported cells, molecules, deviance and D/N |

双侧覆盖要求在左右最近训练片上分别计算 3 个最近 XY 邻居的平均距离，两侧都不超过 0.16 mm。覆盖子集是非均匀整片的补充分析，主结果保留所有测试细胞。

Bilateral support requires mean XY distance to the three nearest neighbors of at most 0.16 mm on each immediately flanking training section. This secondary analysis applies to uneven held-out sections. The primary outcome includes all test cells.

## 空间结构 / Spatial structure

层序相关用于两套采样。其余结构诊断沿用非均匀采样的记录范围。只在拟合完成后使用图谱标签和测试表达。结构诊断的三段标签由训练深度的一维聚类给出，与计数回归的动态规划断点分开。空白代表不适用、未记录或无法计算。

Layer correlation is available for both designs. Other diagnostics follow the uneven study. Atlas labels and held-out expression enter diagnostics after fitting. Three depth clusters learned on the training set are distinct from dynamic programming cuts for count regression. Blanks indicate inapplicability, absence or an undefined value.

| 字段 / Field | 中文 | English |
|---|---|---|
| `abs_rho` | 深度与解剖层号的绝对 Spearman 相关 | Absolute Spearman correlation with layer order |
| `depth`, `inner` | 与邻层图谱距离构造的参考深度的绝对 Pearson 相关、按训练相关定向后的层内相关 | Absolute Pearson correlation with an atlas proxy and signed within-layer correlation oriented on training cells |
| `scs`, `cross`, `qcod` | 3 近邻空间连贯性、跨片邻域校正一致性、层内四分位离散系数 | Three-neighbor spatial coherence, chance-adjusted adjacent-section agreement and within-layer quartile dispersion |
| `ARI`, `NMI` | 三段标签与解剖标签的一致性 | Adjusted Rand index and normalized mutual information against anatomy |
| `boundary_edge_F1` | 12 近邻图上跨标签边与跨预测区域边的 F1 | F1 of label-changing versus predicted boundary edges on a 12-neighbor graph |
| `boundary_Hausdorff`, `boundary_HD95` | 边界边中点之间双向最近距离的最大值、两方向第 95 百分位较大值，单位 mm | Maximum and larger directional 95th percentile of nearest boundary midpoint distances in mm |
| `local_rank*`, `local_gradient_axis_alignment`, `local_angle_deg` | 局部表达梯度矩阵的秩一能量、比例、噪声修正及主轴与深度梯度的绝对余弦和角度 | Local rank-one energy, fractions, noise correction and absolute cosine or angle between dominant expression axis and depth gradient |

局部梯度仅对非均匀整片的 M0、M3、S1 计算。每折最多选 1,000 个测试中心，同层最多 100 个近邻，少于 12 个或局部设计不满足秩与条件数要求时跳过。相对奇异值阈值 0.20。该项使用实测表达作描述性参照，图谱参考深度也依赖现有标注。

Local gradients are evaluated for M0, M3 and S1 on uneven held-out sections. Use at most 1,000 test centers per fold and up to 100 neighbors in the same anatomical layer. Skip neighborhoods with fewer than 12 points or an unsuitable rank or condition number. Relative singular-value threshold is 0.20. These descriptive checks use measured expression or existing annotations.

## 汇总规则 / Aggregation

同一折先对各种子做算术平均。分阶段按训练集选出的重启只贡献一条记录。组内 D/N 为各折平均 D 之和除以各折 N 之和。统一总量和身份均值指标按 N 加权，覆盖子集用自身 N。结构指标在有效折间等权。降幅为 100 × (1 − model / baseline)，胜折只计严格改善。HD_folds 记录 HD95 有效折数。

Average seeds within each fold. The selected two-stage restart contributes one record. Pool fold-mean D over total N. Weight composition and identity sensitivity by N, coverage by supported N and anatomy equally over valid folds. Gain is 100 × (1 − model / baseline). Wins count strict per-fold improvements. HD_folds counts defined HD95 folds.

## 重新评分与重训 / Replay and refit

历史结果表固定不变。`replay` 会按记录逐项核验。原采样 622 条记录从权重重算的 D/N 最大绝对差为 0.00000602 以内。计数误差及层序相关检查容差为 rtol 3e−6、atol 5e−6。非均匀采样 VISC A 第一折从计数重训下列 9 条记录，最大 D/N 差低于 1e−12。

Historical results remain fixed. Replay checks individual records. The maximum absolute D/N deviation from 622 original checkpoint replays was below 0.00000602. The count-deviance and layer-correlation checks use rtol 3e−6 and atol 5e−6. The nine uneven VISC A refits below differed by less than 1e−12 in D/N.

```bash
python -m benchmark train --sampling uneven --case D7_slice_0 --model old_M0 old_M2 old_M3 S1 M2 --aten --out runs/refit-nine
python -m benchmark replay --sampling original --case D7_slice_1 --model old_Equal --out runs/replay-equal
python -m benchmark train --sampling original --case D7_slice_1 --model old_Equal --frozen-features --out runs/refit-equal
```

**已知重训差异。** 原采样 `D7_slice_1` 的 `old_Equal` 历史 D/N 为 1.614129，使用原始训练特征重训得到 1.601494，绝对差 0.012635。当前 CPU 上 Python 和 ATen 路径得到相同重训结果。第一轮记录的 MSE 与历史值已有微小差别，最终入选轮次从 1,000 变为 990。差异原因尚未隔离。保留历史权重和原分数，不按测试成绩挑选版本。

**Known refit discrepancy.** For original `D7_slice_1` and `old_Equal`, the archived D/N was 1.614129. Refitting from the same training factors gave 1.601494, an absolute difference of 0.012635. Python and ATen agreed on the new fit on this CPU. A small MSE difference was already visible at the first epoch and the selected checkpoint shifted from epoch 1,000 to 990. The cause remains unresolved. We keep the archived weights and results without selecting versions by test performance.

## 发布核验 / Release checks

| 核验项 / Check | 结果 / Result |
|---|---|
| 从坐标和种子重建划分 / Reconstructed masks | 63/63 |
| 原采样权重重新评分 / Original checkpoint replay | 622/622，最大绝对 D/N 差 / max absolute difference 6.012 × 10⁻⁶ 以内 / or less |
| 非均匀采样按原脚本重训 / Uneven refit with archived protocol | 660/660，最大绝对 D/N 差 / max absolute difference 2.843 × 10⁻¹⁴ 以内 / or less |
| 非均匀采样从发布权重重新评分 / Uneven checkpoint replay | 660/660，最大绝对 D/N 差 / max absolute difference 2.843 × 10⁻¹⁴ 以内 / or less |
| 自动化测试 / Automated tests | 11/11 |

`python -m benchmark verify` 会读取仓库根目录的 [SHA256SUMS](../SHA256SUMS)，核验输入和归档文件、重建划分并检查训练特征与权重目录。数值评分需另运行 `python -m benchmark replay --out runs/replay`。原采样的 622 条记录仅做了全量重新评分，另做单折重训检查。

`python -m benchmark verify` reads [SHA256SUMS](../SHA256SUMS), validates inputs and artifacts, reconstructs masks and checks factor and checkpoint entries. Run `python -m benchmark replay --out runs/replay` separately for numerical scoring. The original design received a full checkpoint replay and a targeted refit check.
