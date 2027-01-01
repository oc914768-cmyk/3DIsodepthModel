"""Verify, train or replay the section and within-section experiments."""

import os

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"

import argparse
import hashlib
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from .design import COUNT, LEGACY, ROOT, folds, reconstruct
from .geometry import Diagnostics
from .models import features, fit_counts, fit_legacy
from .report import KEY, reference, tables
from .report import verify as verify_tables
from .score import evaluate, load_state

torch.set_num_threads(1)


def verify():
    for line in (ROOT.parent / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Corrupted file: {name}")
    verify_tables()
    ref = reference().set_index(KEY)
    expected = []
    for f in folds():
        features(f, True)
        train, test = reconstruct(f)
        np.testing.assert_array_equal(train, f.tr)
        np.testing.assert_array_equal(test, f.te)
        n = int(f.data[1][f.te].sum())
        with np.load(
            ROOT / "checkpoints" / f.sampling / (f.case + ".npz"), allow_pickle=False
        ) as a:
            for m, s in f.jobs():
                k = (f.sampling, f.case, m, s)
                expected.append(k)
                v = ref.loc[k]
                assert (v.N, v.ntrain, v.ntest) == (n, len(f.tr), len(f.te))
                assert a[f"{m}/{s}/curve"].shape == ((303, 3) if m in LEGACY else (16,))
                assert f"{m}/{s}/alpha" in a.files
    assert not ref.index.has_duplicates and set(expected) == set(ref.index)
    print(f"Checksums, splits, tables and {len(expected)} model records verified.")


def run_fold(task):
    f, args = task
    rows = []
    folder = args.out / f.sampling / f.case
    folder.mkdir(parents=True)
    diagnostic = Diagnostics(f) if f.sampling == "uneven" else None
    train = args.action == "train"
    feats = None
    archive = (
        None
        if train or args.weights
        else np.load(
            ROOT / "checkpoints" / f.sampling / (f.case + ".npz"), allow_pickle=False
        )
    )
    try:
        for m, s in f.jobs():
            if args.model and m not in args.model:
                continue
            tag = f"{m}_{s}"
            if train:
                if m in LEGACY:
                    if feats is None:
                        feats = features(f, args.frozen_features)
                        np.savez_compressed(folder / "features.npz", **feats)
                    w = fit_legacy(
                        f, m, s, feats, args.out / "fast.so" if args.aten else None
                    )
                else:
                    w = fit_counts(f, m, s)
                np.savez_compressed(folder / (tag + ".npz"), **w)
            elif args.weights:
                with np.load(
                    args.weights / f.sampling / f.case / (tag + ".npz"),
                    allow_pickle=False,
                ) as saved:
                    w = dict(saved)
            else:
                w = load_state(archive, m, s)
            path = folder / (tag + "_predictions.npz") if args.export else None
            rows.append(evaluate(f, m, s, w, diagnostic, path))
    finally:
        if archive is not None:
            archive.close()
    print(f.sampling, f.case, len(rows), flush=True)
    return rows


def check_scores(data, strict):
    truth = reference().set_index(KEY)
    result = data.set_index(KEY)
    expected = truth.loc[result.index]
    assert expected.index.is_unique
    delta = pd.DataFrame(index=result.index)
    for col in expected:
        a = expected[col]
        if col in ("group", "task", "fold", "N", "ntrain", "ntest", "scopes"):
            np.testing.assert_array_equal(result[col], a)
            continue
        if col not in result:
            assert a.isna().all(), col
            continue
        b = result[col]
        delta[col] = b - a
        if strict:
            # Floating point differences can affect near-tied ranks and extrapolated count totals.
            rtol, atol = (
                (3e-6, 5e-6)
                if col in ("D", "DN", "DN_comp", "avgID", "abs_rho")
                else (1e-6, 1e-6)
            )
            np.testing.assert_allclose(
                b, a, rtol=rtol, atol=atol, equal_nan=True, err_msg=col
            )
    return delta


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks enabled.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["verify", "replay", "train"])
    p.add_argument("--sampling", choices=["original", "uneven"])
    p.add_argument("--case", help="e.g. D7_slice_0")
    p.add_argument("--model", nargs="+", choices=LEGACY + COUNT)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, help="new output directory")
    p.add_argument(
        "--export",
        action="store_true",
        help="save predicted counts, depth and deviance",
    )
    p.add_argument(
        "--frozen-features",
        action="store_true",
        help="train using supplied training-only GLM-PCA features",
    )
    p.add_argument(
        "--aten", action="store_true", help="compile the optional CPU backend with g++"
    )
    p.add_argument(
        "--weights", type=Path, help="replay a training run with the same filters"
    )
    args = p.parse_args()
    if args.weights and args.action != "replay":
        p.error("--weights only applies to replay")
    if (args.aten or args.frozen_features) and args.action != "train":
        p.error("Training flags only apply to train")
    if args.action == "verify":
        return verify()
    if not args.out or args.workers < 1:
        p.error("Specify a new --out directory and positive --workers.")
    selected = [
        f
        for f in folds(args.sampling, args.case)
        if any(not args.model or m in args.model for m, s in f.jobs())
    ]
    if not selected:
        p.error("No eligible jobs. ZPerm requires a seen section.")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.aten:
        from .accel import build

        build(args.out / "fast.so")
    meta = dict(
        arguments=vars(args),
        python=sys.version,
        platform=platform.platform(),
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        pandas=pd.__version__,
    )
    (args.out / "environment.json").write_text(
        json.dumps(meta, default=str, indent=2) + "\n"
    )
    tasks = [(f, args) for f in selected]
    if args.workers == 1:
        recs = list(map(run_fold, tasks))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            recs = list(pool.map(run_fold, tasks))
    data = pd.DataFrame([r for group in recs for r in group]).sort_values(KEY)
    data.to_csv(args.out / "seeds.csv", index=False)
    for name, v in tables(data).items():
        if len(v):
            v.to_csv(args.out / (name + ".csv"), index=False)
    delta = check_scores(data, args.action == "replay" and not args.weights)
    delta.to_csv(args.out / "deltas.csv")
    if args.weights:
        prior = pd.read_csv(
            args.weights / "seeds.csv", float_precision="round_trip"
        ).set_index(KEY)
        now = data.set_index(KEY)
        for metric in ("DN", "D", "DN_comp"):
            np.testing.assert_allclose(
                now[metric], prior.loc[now.index, metric], rtol=3e-6, atol=5e-6
            )
    print(
        f"{len(data)} scores. Maximum absolute D/N difference: {delta.DN.abs().max():.8g}"
    )


if __name__ == "__main__":
    main()
