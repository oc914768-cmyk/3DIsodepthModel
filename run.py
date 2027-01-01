"""Public CPU entry point. No credentials or original experiment directory required."""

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
import torch
import scipy
import sklearn
from src import experiment as exp, design as ds, metrics

torch.set_num_threads(1)


def verify():
    for entry in (ds.ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = entry.split("  ", 1)
        if hashlib.sha256((ds.ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError("Checksum mismatch: " + path)
    ref = pd.read_csv(ds.ROOT / "reference/folds.csv")
    assert set(ref.case) == set(ds.cases()) and len(ref) == 22
    metrics.compare(ref)
    for case in ds.cases():
        x, a, rows, tr, te, rank, seed = ds.split(case)
        ok = ds.coverage(x, rank, te)
        n = a["Y"][rows[te]].sum(1)
        pair = ref[ref.case == case]
        assert (pair.N == n.sum()).all() and (pair.covered_N == n[ok].sum()).all()
        assert (pair.support == ok.sum()).all() and (pair.seed == seed).all()
    return ref


def execute(task):
    case, mode, folder, export = task
    if mode == "train":
        exp.train(case, folder)
    rows = [exp.score(case, m, folder, export) for m in ["M2", "M3"]]
    print(case, *[round(float(row["DN"]), 7) for row in rows], flush=True)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "train", "score"])
    parser.add_argument(
        "--out", type=Path, default=Path("runs/full"), help="Fresh results directory"
    )
    parser.add_argument(
        "--weights", type=Path, default=ds.ROOT / "reference/weights", help="score only"
    )
    parser.add_argument("--case", choices=ds.cases())
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--export", action="store_true", help="Export test-level arrays during training"
    )
    args = parser.parse_args()
    if args.workers < 1 or (args.export and args.mode != "train"):
        parser.error("Use positive workers and --export only with train")
    ref = verify()
    if args.mode == "verify":
        print(metrics.aggregate(ref).to_string(index=False))
        print("Checksums, split IDs, exposures and coverage verified. No training.")
        return
    tasks = [args.case] if args.case else ds.cases()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        platform=platform.platform(),
        cpu=torch.backends.cpu.get_cpu_capability(),
        threads=torch.get_num_threads(),
        workers=args.workers,
        mode=args.mode,
        cases=tasks,
    )
    (args.out / "environment.json").write_text(json.dumps(env, indent=2))
    folder = args.out if args.mode == "train" else args.weights
    jobs = [(k, args.mode, folder, args.export) for k in tasks]
    if args.workers == 1:
        results = list(map(execute, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(execute, jobs))
    scores = pd.DataFrame(sum(results, [])).sort_values(["case", "model"])
    scores.to_csv(args.out / "folds.csv", index=False)
    summary = metrics.aggregate(scores)
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.to_string(index=False))
    metrics.compare(scores)
    print("Reference check passed for", len(scores), "model-fold pairs.")


if __name__ == "__main__":
    main()
