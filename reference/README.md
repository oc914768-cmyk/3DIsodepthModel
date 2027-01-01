# Reference files

| File | Meaning |
|---|---|
| [sections.csv](sections.csv) | Every original section with its zero-based rank, original position and inclusion decision. Empty ranks belong to excluded sections. |
| [sampling.csv](sampling.csv) | Original and retained counts, Pearson correlations and minima over all same-size subsets. |
| [design.csv](design.csv) | The 11 archived interior-section splits, fold seeds and held-out ID hashes. |
| [folds.csv](folds.csv) | The 22 archived rows corresponding to the matched-range control and physical Z. D is total deviance, N is total observed panel count and DN is D/N. Support counts bilaterally covered cells. |
| [summary.csv](summary.csv) | Molecule-weighted pooled scores and wins, calculated separately for all cells and covered cells. |
| [influence.csv](influence.csv) | Paired gain per fold, the pooled gain after omitting that fold, and sensitivity to normalizing predicted totals. The latter is one group-level value repeated across its folds. An empty covered gain means zero covered cells. |
| [checkpoints.csv](checkpoints.csv) | Selected restart (zero-based), epoch (one-based), training MSE, depth calibration, segmentation cost, exposure median, cutpoints, segment sizes, selected slopes, bounded fits and zero-count groups. |
| [training.csv.gz](training.csv.gz) | Training feature MSE at all 101 checkpoints per restart, for three restarts × 22 fits. |
| [weights](weights/) | One NPZ per model and fold from the verified refit. Contains float tensors under `net_` keys, row indices, gene order, coordinate and depth transforms, cuts, Poisson intercepts and slopes, selection masks and diagnostics. Load with `allow_pickle=False`. |

The original run clipped 25 log means for D7 fold 1 M3 and two for D8 fold 0 M2. All other fits recorded zero. These counts describe individual cell–gene predictions, not entire cells. All predictions remain in the evaluation.

Run `python run.py score --out runs/replay` for checkpoint-based predictions. To regenerate the sampling and omission tables run `python tools/audit.py --out runs/audit`. The [methods](../docs/methods.md) define the scoring rules.
