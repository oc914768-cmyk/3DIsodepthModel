# Experimental protocol

## Question and scope

The contrast tests whether the published relative section positions provide predictive information beyond section order under a common global span. In this spacing protocol and in `reference/`, **M2 denotes `old_Equal`, the matched-range ordinal control, and M3 denotes `old_M3`**. In the [full benchmark](../benchmark/README.md), `M2` instead denotes the end-to-end One-hot model (`old_M2` is its two-stage counterpart); use `old_Equal` and `old_M3` to reproduce this spacing comparison. The protocol reuses the three-dimensional single-depth network developed in the earlier experiments. The change in this experiment was the selection of sections and the re-indexing of retained ranks. M3 has no separate low-frequency constraint.

## Sampling and pairing

Sort distinct Z values within each input group. Apply the frozen zero-based indices from [design.py](../src/design.py). The exact positions are in [sampling.csv](../reference/sampling.csv).

| Group | Section indices | Original → retained | Pearson r before → after |
|---|---|---:|---:|
| DG | 0, 10, 11, 12, 13, 14, 15 | 16 → 7 | 0.9986 → 0.8520 |
| D7 | 0, 3, 4, 5, 6 | 7 → 5 | 0.9948 → 0.9363 |
| D8 | 0, 3, 4, 5, 6 | 7 → 5 | 0.9962 → 0.9539 |

The correlation is between section rank and Z, one observation per section. Both VISC selections minimize r over their 21 five-section subsets. DG follows the archived selection, with r = 0.8520 versus a minimum possible 0.8460. Rank and Z remain ordered and strongly correlated. Varying section density also changes training support, tissue composition and sample size. Comparisons across sampling schemes cannot isolate a single cause.

In each fold, hold out every cell of one interior retained section. Both endpoints remain in training. Only the retained ordering, the target position within that ordering, and the common scale are available to M2. The discarded sections leave no gaps in its sequence. Each model sees the same training and evaluation IDs. [design.csv](../reference/design.csv) pins counts, seeds, test positions and SHA-256 of test IDs in source row order, joined by LF without a trailing LF. Integer indices inside the checkpoints refer to the full regional input tables.

For training-coordinate minima and maxima $l,h$, compute $c=(l+h)/2$ and one scale $s=\max_j(h_j-l_j)/2$. M3 receives $(x-c)/s$ for the three-vector of physical coordinates. M2 keeps both normalized planar coordinates and replaces the third column with K equally spaced values spanning the training minimum and maximum normalized Z. This shares global extent and removes local spacing differences. All transformations use the full precision of the archived Z values before casting inputs to float32.

## Training

1. **Exposure and gene order.** For each training cell, divide its panel sum by the median training panel sum. Sort all 500 genes by decreasing variance of log1p counts divided by exposure inside the logarithm, using stable ties. No gene is removed. One training-only feature fit is shared by both variants.
2. **Poisson GLM-PCA.** Initialize six factors by randomized SVD of centered log1p rates. Optimize the negative Poisson log likelihood with log exposure as offset and 0.01 times the sum of the two mean squared factor and loading values. Adam uses learning rate 0.03 for 200 epochs. A quadratic continuation above log rate 20 guards the exponential. Center, rotate via QR/SVD and standardize the training factors with a standard deviation floor of 1e−6. No held-out counts are projected.
3. **Network.** The encoder widths are 3 → 20 → 20 → 1 and the decoder widths are 1 → 20 → 20 → 6. Hidden layers use ReLU. The bottleneck is scalar. Minimize six-feature MSE with Adam at 0.001 for 1,000 epochs per restart, betas (0.9, 0.999), epsilon 1e−8, no weight decay or scheduling. Both stages reshuffle each epoch and partition into ceil(n/512) nearly equal batches. CPU tensors use float32.
4. **Selection.** In ascending target order the base seeds are 1617125625, 847197450, 1830681014, 1472707255 and 358495469. D7 and D8 use the first three. Restart r uses base + 1009r for r = 0, 1, 2. Evaluate training MSE at epoch 1 and every 10 epochs. Keep the lowest finite training MSE with training depth SD > 1e−6. Standardize depth using the selected training mean and SD. Test performance never selects a restart.
5. **Segmentation.** Fit three intervals by dynamic programming on sorted training depth, minimizing the sum of within-interval linear feature residuals. Candidate boundaries use a 200-bin equal-width grid and require distinct adjacent depths. Each interval needs at least 30 cells and nonzero depth variance. Place the selected cuts halfway between adjacent observations. A value exactly on a cut enters the upper interval.
6. **Expression.** For each segment and gene fit $\log\mu_{ig}=\log e_i+\alpha_{kg}+\beta_{kg}d_i$. Profile the intercept and solve the slope equation by 40 bisections on [−30, 30]. Keep slopes with a training likelihood-ratio p-value < 0.10, otherwise return the intercept-only fit. A zero count sum uses a floor of 1e−8 for the intercept. This threshold controls model selection and does not constitute a discovery claim. Log means are clipped to [−30, 30] and the means have a final 1e−12 floor. The observed test panel sum sets exposure at inference. Predicting unknown library size is outside the task.

## Evaluation

For measured counts $y$ and predicted means $\mu$, compute

$$D=2\sum_{i,g}\left[y_{ig}\log(y_{ig}/\mu_{ig})-y_{ig}+\mu_{ig}\right],\qquad N=\sum_{i,g}y_{ig}.$$

The logarithmic term contributes zero at zero counts. Pool within a dataset as $\sum_f D_f/\sum_f N_f$. The percentage gain uses the unrounded pooled values. Wins count strictly smaller D/N in paired folds. The main score allows predicted totals to differ from observed totals. The secondary `normalized_DN` rescales each predicted vector to its observed panel total.

**Bilateral coverage.** For each test cell, use the immediately lower and higher retained training sections. On each section compute the mean XY distance to the three nearest cells. Both means must be ≤ 0.16 mm. Use the identical mask for both models. DG 6.8 mm has zero covered cells, so its covered contribution is D = N = 0 and its covered ratio is undefined. Keep the entire fold in the primary analysis. This filter addresses local XY support only.

**Limits.** The comparison measures interpolation conditional on known panel size. Sampling was exploratory. Neighboring folds share training cells, and two regions share one animal. No independent-animal significance test is implied. These scores alone cannot identify a unique biological depth or demonstrate better anatomy, extrapolation or a general benefit for every model.

## References

- Chitra et al., [Mapping the topography of spatial gene expression with interpretable deep learning](https://doi.org/10.1038/s41592-024-02503-3), Nature Methods. This study adapts the single-depth idea for a distinct evaluation protocol.
- Allen Institute for Brain Science and collaborators, [Allen Brain Cell Atlas](https://alleninstitute.github.io/abc_atlas_access/intro.html). See [data sources](../data/README.md) for the study-specific attribution, licenses and modifications.
