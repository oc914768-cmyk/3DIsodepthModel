"""Pool over molecules after seed averaging within each fold."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ["sampling", "case", "model", "seed"]
FOLD = ["sampling", "case", "group", "task", "fold", "model"]
GROUP = ["sampling", "group", "task", "model"]


def reference():
    return pd.read_csv(ROOT / "results/seeds.csv", float_precision="round_trip")


def tables(d):
    assert not d.duplicated(KEY).any()
    np.testing.assert_allclose(d.D / d.N, d.DN, rtol=1e-11)
    for key in ["N", "ntrain", "ntest"]:
        assert (d.groupby(["sampling", "case"])[key].nunique() == 1).all()
    by = d.groupby(FOLD)
    f = (
        by.mean(numeric_only=True)
        .drop(columns="seed")
        .join(by.DN.agg(seed_min="min", seed_max="max", seeds="size"))
        .reset_index()
    )
    if "covered_N" in f:
        f["Dcov"] = f.covered_D / f.covered_N
    rows = []
    for k, v in f.groupby(GROUP):
        row = dict(zip(GROUP, k))
        row.update(folds=len(v), N=int(v.N.sum()), DN=v.D.sum() / v.N.sum())
        for name in ["DN_comp", "avgID"]:
            if name in v:
                row[name] = np.average(v[name], weights=v.N)
        if "covered_N" in v and v.covered_N.sum() > 0:
            row["Dcov"] = v.covered_D.sum() / v.covered_N.sum()
        for col in [
            "abs_rho",
            "outside",
            "scs",
            "cross",
            "qcod",
            "depth",
            "inner",
            "ARI",
            "NMI",
            "boundary_edge_F1",
            "boundary_Hausdorff",
            "boundary_HD95",
            "local_gradient_axis_alignment",
            "local_angle_deg",
            "local_rank1_energy",
            "local_rank1_fraction",
            "local_rank1_energy_corrected",
            "local_rank1_fraction_corrected",
        ]:
            if col in v:
                row[col] = v[col].mean()
        if "boundary_HD95" in v:
            row["HD_folds"] = v.boundary_HD95.count()
        rows.append(row)
    pairs = []
    for key, g in f.groupby(GROUP[:-1]):
        for ref in ["S1", "old_M3"]:
            target = g[g.model == ref].set_index("case").sort_index()
            if target.empty:
                continue
            for name, u in g.groupby("model"):
                if name == ref or (ref == "old_M3" and name != "old_Equal"):
                    continue
                b = u.set_index("case").sort_index()
                pd.testing.assert_series_equal(target.N, b.N)
                row = dict(zip(GROUP[:-1], key))
                row.update(
                    model=ref,
                    baseline=name,
                    folds=len(b),
                    wins=int((target.DN < b.DN).sum()),
                    DN=target.D.sum() / b.N.sum(),
                    baseline_DN=b.D.sum() / b.N.sum(),
                    gain_pct=100 * (1 - target.D.sum() / b.D.sum()),
                    normalized_gain_pct=100
                    * (1 - (target.DN_comp * b.N).sum() / (b.DN_comp * b.N).sum()),
                    median_fold_gain_pct=100 * np.median(1 - target.DN / b.DN),
                )
                if "covered_N" in b and b.covered_N.sum() > 0:
                    pd.testing.assert_series_equal(target.covered_N, b.covered_N)
                    row["bilateral_gain_pct"] = 100 * (
                        1 - target.covered_D.sum() / b.covered_D.sum()
                    )
                pairs.append(row)
    return dict(folds=f, summary=pd.DataFrame(rows), comparisons=pd.DataFrame(pairs))


def verify():
    d = reference()
    assert d.groupby("sampling").size().to_dict() == {"uneven": 660, "original": 622}
    t = tables(d)
    for name, table in t.items():
        expected = pd.read_csv(
            ROOT / "results" / f"{name}.csv", float_precision="round_trip"
        )
        pd.testing.assert_frame_equal(
            table, expected, check_dtype=False, rtol=1e-10, atol=1e-12
        )
    f = t["folds"]
    sub = f[
        (f.sampling == "uneven")
        & (f.task == "slice")
        & f.model.isin(["old_Equal", "old_M3"])
    ].copy()
    sub["model"] = sub.model.map({"old_Equal": "M2", "old_M3": "M3"})
    original = pd.read_csv(ROOT.parent / "reference/folds.csv")
    for field in [
        "D",
        "N",
        "DN",
        "covered_D",
        "covered_N",
        "support",
        "ntest",
        "ntrain",
    ]:
        np.testing.assert_allclose(
            sub.set_index(["case", "model"])[field].sort_index(),
            original.set_index(["case", "model"])[field].sort_index(),
            rtol=1e-10,
        )
    assert (
        t["comparisons"]
        .query("sampling=='uneven' and task=='slice' and model=='old_M3'")
        .wins.sum()
        == 9
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
        for name, v in tables(reference()).items():
            v.to_csv(args.out / (name + ".csv"), index=False)
    else:
        verify()
        print("Verified 1,282 records, derived tables and 9/11 paired wins.")
