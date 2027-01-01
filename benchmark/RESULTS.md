# 结果与解读 / Findings

[实验方案 / Protocol](README.md) · [所有场景 / Full summary](results/summary.csv) · [配对比较 / Paired comparisons](results/comparisons.csv) · [逐折 / Folds](results/folds.csv) · [逐种子 / Seeds](results/seeds.csv)

同一折先对种子取平均，组内再按实测分子数合并。D/N 越低越好。正降幅表示前者优于对照。各折共享训练细胞，三个数据集来自两只动物。

Average seeds within folds, then pool over observed molecules in each dataset. Lower D/N is better. Positive gains favor the first model. Folds share training cells and the three datasets represent two animals.

## 1. 同一网络下的间距贡献 / Spacing under a fixed architecture

| 采样 / Sampling | 数据集 / Dataset | M2 Equal | M3 | 降幅 / Gain | M3 胜折 / Wins | 双侧覆盖降幅 / Bilateral gain |
|---|---|---:|---:|---:|---:|---:|
| 原始 / Original | DG | 2.4570 | 2.2897 | +6.81% | 3/5 | — |
| 原始 / Original | VISC A | 1.7251 | 1.6659 | +3.43% | 3/5 | — |
| 原始 / Original | VISC B | 2.2948 | 2.3142 | −0.85% | 2/5 | — |
| 非均匀 / Uneven | DG | 2.4948 | 2.2692 | +9.05% | 4/5 | +4.07% |
| 非均匀 / Uneven | VISC A | 1.9494 | 1.7366 | +10.91% | 2/3 | +11.76% |
| 非均匀 / Uneven | VISC B | 2.2206 | 2.1587 | +2.79% | 3/3 | +2.81% |

`old_M3` 与 `old_Equal` 使用相同的网络、初始化和坐标尺度。原采样 M3 赢 8/15 折，非均匀采样赢 9/11 折。删片改变了样本量、训练密度和测试目标，无法单凭两套胜率之差估计抽片的因果效应。非均匀 DG 的统一总量降幅仅 2.62%，表明总量校准对原始 9.05% 有影响。去掉 DG 7.2 mm 或 VISC A 7.8 mm 后，组内降幅分别降至 2.09% 和 1.76%。详见[逐折影响](../reference/influence.csv)。

The matched encodings share the architecture, initialization and coordinate range. M3 wins 8/15 original folds and 9/11 uneven folds. Removing sections changes sample size, sampling density and targets. The change in win rate cannot identify a causal effect of resampling. In uneven DG, equalizing predicted totals reduces the gain to 2.62%. Removing DG 7.2 mm or VISC A 7.8 mm reduces the respective gains to 2.09% and 1.76%. See the [influence analysis](../reference/influence.csv).

## 2. S1 整片预测 / S1 on unseen sections

| 非均匀 / Uneven | S1 D/N | 对 M3 降幅 / vs M3 | 对 M0 / vs M0 | 对端到端 One-hot / vs count One-hot | 对端到端序号 / vs count ranks |
|---|---:|---:|---:|---:|---:|
| DG | 1.7758 | +21.74% | −1.01% | +15.68% | +4.81% |
| VISC A | 1.6407 | +5.52% | −0.67% | +3.62% | +0.49% |
| VISC B | 2.1752 | −0.76% | +0.88% | +11.18% | −0.05% |

S1 相对 M3 的胜折为 4/5、2/3、0/3。S1 在三个数据集的整片预测均优于端到端 One-hot，和端到端序号在 VISC 上很接近。M0 在 DG 与 VISC A 最优，M3 在 VISC B 最优。S1 同时改变了输入约束、训练目标和解码方式，当前对照无法单独估计低频项的贡献。

S1 wins 4/5, 2/3 and 0/3 folds against M3. It beats count One-hot on all three datasets and comes close to count ranks in VISC. M0 has the lowest pooled error in DG and VISC A. M3 leads VISC B. S1 changes input constraints, objective and decoder together, so these comparisons cannot isolate the low-frequency term.

## 3. 已见片预测 / Prediction on seen sections

| 非均匀 / Uneven | 片内 20% 最优 / Best cell20 | D/N | XY 分块最优 / Best XY | D/N |
|---|---|---:|---|---:|
| DG | Shuffle | 1.4373 | old_M0 | 1.9512 |
| VISC A | M2 | 1.4853 | Ordinal | 1.4911 |
| VISC B | old_Equal | 2.1186 | Ordinal | 2.1319 |

已见片的身份可以从训练细胞中学习。非均匀采样下，端到端 One-hot 在三个数据集的片内留出和 XY 分块任务上均优于 S1。整片留出时身份从未出现，默认采用全零编码。`avgID` 给出身份边际化敏感性分析。全量拟合只反映训练表现。

For seen sections the model can learn section-specific effects. Under uneven sampling, count One-hot outperforms S1 on cell20 and XY in all three datasets. Unseen sections receive zero indicators. The `avgID` sensitivity score averages predictions over known identities. Full-data fit is diagnostic only.

## 4. 异常与结构 / Outliers and anatomy

保留所有预定折。VISC A 的 `old_Shuffle` 在 7.8 mm 上 D/N 达 97.7123，统一总量后为 2.0570。其三折合并值为 41.4034，不能作为物理间距贡献的估计。身份列重排保留了身份，未知类别外推与独立基因回归的总量失配值得单独检查。

All scheduled folds remain in the tables. VISC A `old_Shuffle` reaches 97.7123 at 7.8 mm and 2.0570 after matching predicted totals. Its pooled D/N of 41.4034 cannot estimate the spacing effect. Column shuffling preserves identity. Unknown-category extrapolation and total-count calibration warrant inspection.

非均匀整片留出中，S1 的层序绝对 Spearman 相关在 DG、VISC A、VISC B 分别为 0.3976、0.9518、0.9564。相对 M3，S1 的图谱参考深度相关在 DG 提高，在两个 VISC 数据集下降。表达预测性能与结构恢复需分开报告。已有解剖标注不能证明发现了新的生物学结构。

On uneven held-out sections S1 has absolute layer Spearman correlations of 0.3976, 0.9518 and 0.9564 in DG, VISC A and VISC B. Its atlas-depth correlation exceeds M3 in DG and falls below M3 in both VISC datasets. Predictive and anatomical results should be read separately. Existing labels cannot establish discovery of new structures.
