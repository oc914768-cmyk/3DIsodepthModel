"""Optional reconstruction from pinned ABC Atlas objects. Compare against the distributed input snapshots."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
import pandas as pd
from sampling import subsample
from scipy.sparse import csr_matrix

DATA = Path(__file__).resolve().parents[1] / "data"


def acquire(root, fetch):
    for rel, item in json.loads((DATA / "release.json").read_text()).items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if fetch and not p.exists():
            url = item["url"]
            assert url.startswith(
                "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
            )
            tmp = p.with_suffix(".part")
            with urlopen(url, timeout=180) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 1024**2)
            tmp.replace(p)
        with p.open("rb") as fin:
            if (
                p.stat().st_size != item["size"]
                or hashlib.file_digest(fin, "md5").hexdigest() != item["file_hash"]
            ):
                raise ValueError("Source integrity failure: " + str(p))


def subset(file, mask):
    return pd.concat(
        t.loc[mask(t)]
        for t in pd.read_csv(
            file,
            dtype={"cell_label": str},
            chunksize=200000,
            float_precision="round_trip",
        )
    )


def candidates(src, g):
    dg = g == "DG"
    n = "B" if g == "D8" else "A"
    atlas = pd.read_csv(src / "atlas.csv").set_index("parcellation_index")
    indices = atlas.index[atlas.structure.eq("DG" if dg else "VISC")]
    cc = subset(
        src / f"{n}ccf.csv", lambda t: (t.z < 5.7) & t.parcellation_index.isin(indices)
    )
    cc = cc.rename(
        columns=dict(
            zip(["x", "y", "z"], ["ap", "dv", "ml"] if dg else ["ccfx", "ccfy", "ccfz"])
        )
    )
    if n == "A":
        rec = subset(src / "Arec.csv", lambda t: t.cell_label.isin(cc.cell_label))
        cc = cc.merge(rec, on="cell_label", suffixes=("", "_rec"), validate="1:1")
    cc["region"] = cc.parcellation_index.map(atlas.structure)
    cc["label" if dg else "layer"] = cc.parcellation_index.map(atlas.substructure)
    cols = ["cell_label", "brain_section_label", "donor_label", "cluster_alias"] + (
        ["x", "y", "z"] if n == "B" else []
    )
    meta = subset(src / f"{n}meta.csv", lambda t: t.cell_label.isin(cc.cell_label))[
        cols
    ]
    m = cc.merge(meta, on="cell_label", validate="1:1").rename(
        columns={"brain_section_label": "section"}
    )
    if dg:
        m["side"] = "A"
        m["layer"] = m.label.map({"DG-mo": 1, "DG-sg": 2, "DG-po": 3})
        m["zi"] = np.rint(m.z * 10).astype(int)
        assert len(m) == 24894
    else:
        m = m.drop(columns=["parcellation_index_rec"], errors="ignore")
        m["subclass"] = m.cluster_alias.map(
            pd.read_csv(src / "tax.csv").set_index("cluster_alias").subclass
        )
        counts = m.groupby("section").agg(
            count=("z", "size"), z=("z", "median"), layers=("layer", "nunique")
        )
        sections = (
            counts.query("layers==6")
            .sort_values(["count", "z"], ascending=[False, True])
            .head(7)
        )
        assert len(sections) == 7
        m = m[m.section.isin(sections.index)].copy()
    return m, n


def extract(src, g):
    m, n = candidates(src, g)
    with h5py.File(src / f"{n}exp.h5ad") as f:
        labels = f["obs/cell_label"]
        wanted = set(m.cell_label)
        index = {
            v: i
            for a in range(0, len(labels), 100000)
            for i, v in enumerate(labels.asstr()[a : a + 100000], a)
            if v in wanted
        }
        m["row"] = m.cell_label.map(index)
        assert m.row.nunique() == len(m)
        m = m.sort_values("row").reset_index(drop=True)
        rows = m.row.to_numpy()
        sections = f["obs/brain_section_label"]
        assert (
            sections["categories"].asstr()[:][sections["codes"][:][rows]] == m.section
        ).all()
        genes = f["var/gene_identifier"].asstr()[:].astype(str)
        names = f["var/gene_symbol"].asstr()[:].astype(str)
        x = f["X"]
        if n == "A":
            keep = ~np.char.startswith(genes, "Blank-")
            size = 20000
            ptr = x["indptr"][:]
        else:
            panel = pd.read_csv(DATA / "panel.csv")
            assert np.array_equal(panel.id, genes)
            keep = panel.use.to_numpy()
            size = x.chunks[0]
        assert keep.sum() == 500
        y = np.empty((len(rows), 500), dtype=np.int32)
        for block in np.unique(rows // size):
            start = block * size
            end = min(len(labels), start + size)
            ix = np.flatnonzero(rows // size == block)
            if n == "A":
                lo, hi = ptr[start], ptr[end]
                mat = csr_matrix(
                    (x["data"][lo:hi], x["indices"][lo:hi], ptr[start : end + 1] - lo),
                    shape=(end - start, len(genes)),
                )
                vals = mat[rows[ix] - start].toarray()[:, keep]
            else:
                vals = x[start:end][rows[ix] - start][:, keep]
            assert np.all(vals >= 0) and np.array_equal(vals, np.round(vals))
            y[ix] = vals
    if g != "DG":
        m = subsample(m[y.sum(1) > 0], 20261218)
        y = y[m.index]
    else:
        m["total"] = y.sum(1)
    return m.reset_index(drop=True), dict(
        ids=m.cell_label.to_numpy(str), genes=genes[keep], names=names[keep], Y=y
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public objects (about 11 GB)",
    )
    args = p.parse_args()
    acquire(args.root, args.download)
    out = args.root / "rebuilt"
    out.mkdir(exist_ok=False)
    for g in ["DG", "D7", "D8"]:
        m, a = extract(args.root / "sources", g)
        ref = pd.read_csv(
            DATA / f"{g}.csv.gz",
            dtype={"cell_label": str},
            float_precision="round_trip",
        )
        m = m[ref.columns]
        pd.testing.assert_frame_equal(m, ref, check_dtype=False, rtol=1e-13, atol=1e-13)
        with np.load(DATA / f"{g}.npz") as original:
            for k, v in a.items():
                np.testing.assert_array_equal(v, original[k])
        m.to_csv(out / f"{g}.csv.gz", index=False)
        np.savez_compressed(out / f"{g}.npz", **a)
        print(g, "verified", len(m))


if __name__ == "__main__":
    main()
