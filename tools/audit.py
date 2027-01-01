"""Recreate the design and sensitivity tables from pinned inputs and fold scores."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import design as ds


def correlation(v):
    return np.corrcoef(np.arange(len(v)), v)[0, 1]


def calculate(scores):
    sampling = []
    impact = []
    for group, selection in ds.KEEP.items():
        x, _ = ds.load(group)
        z = np.unique(x[:, 2])
        kept = z[selection]
        minr = min(map(correlation, combinations(z, len(kept))))
        sampling.append(
            dict(
                group=group,
                original=len(z),
                retained=len(kept),
                original_cells=len(x),
                cells=np.isin(x[:, 2], kept).sum(),
                original_r=correlation(z),
                retained_r=correlation(kept),
                min_possible_r=minr,
                z_mm="|".join(map(str, kept)),
            )
        )
        subset = scores[scores.case.str.startswith(group + "_")]
        a, b = [
            subset[subset.model == m].set_index("case").sort_index()
            for m in ["M2", "M3"]
        ]
        assert a.index.equals(b.index) and len(a) == len(kept) - 2 and a.N.equals(b.N)
        for i, case in enumerate(a.index):
            v = a.loc[case]
            w = b.loc[case]
            impact.append(
                dict(
                    case=case,
                    target_mm=kept[i + 1],
                    left_mm=kept[i],
                    right_mm=kept[i + 2],
                    support=v.support,
                    ntest=v.ntest,
                    coverage_fraction=v.support / v.ntest,
                    gain_pct=100 * (1 - w.D / v.D),
                    bilateral_gain_pct=100 * (1 - w.covered_D / v.covered_D)
                    if v.covered_N
                    else np.nan,
                    remaining_gain_pct=100
                    * (1 - b.D.drop(case).sum() / a.D.drop(case).sum()),
                    normalized_group_gain_pct=100
                    * (1 - (b.normalized_DN @ b.N) / (a.normalized_DN @ a.N)),
                )
            )
    return pd.DataFrame(sampling), pd.DataFrame(impact)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=ds.ROOT / "reference/folds.csv")
    p.add_argument("--out", type=Path, default=Path("runs/audit"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in zip(
        ["sampling", "influence"], calculate(pd.read_csv(args.scores))
    ):
        table.to_csv(args.out / (name + ".csv"), index=False)
        print(table.to_string(index=False))
