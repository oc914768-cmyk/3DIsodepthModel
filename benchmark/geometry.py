"""Post-fit atlas and spatial diagnostics from the nonuniform protocol."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from .design import dataset as load

LOCAL_K, LOCAL_MAX_POINTS, RANK_RATIO = 100, 1000, 0.20
BOUNDARY_K = 12


def label_mask(a):
    return np.array(
        [x is not None and str(x).lower() not in ("nan", "none", "<na>", "") for x in a]
    )


def cosine_rows(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1) & (na > 1e-9) & (nb > 1e-9)
    c = np.full(len(a), np.nan)
    c[ok] = np.clip((a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok]), -1, 1)
    return c


def nanmean(v):
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def boundary_eval(lab, te, xyz, labels):
    out = dict(
        ARI=np.nan,
        NMI=np.nan,
        boundary_edge_F1=np.nan,
        boundary_Hausdorff=np.nan,
        boundary_HD95=np.nan,
        boundary_true_edges=0,
        boundary_pred_edges=0,
        n_labeled=0,
    )
    if labels is None:
        return out
    ix = te[label_mask(labels[te])]
    out["n_labeled"] = len(ix)
    if len(ix) < 3 or len(np.unique(labels[ix])) < 2:
        return out
    y = labels[ix].astype(str)
    pred = lab[ix]
    x = xyz[ix]
    out.update(
        ARI=adjusted_rand_score(y, pred), NMI=normalized_mutual_info_score(y, pred)
    )
    nnidx = cKDTree(x).query(x, k=min(BOUNDARY_K + 1, len(x)))[1]
    i = np.repeat(np.arange(len(x)), nnidx.shape[1] - 1)
    j = nnidx[:, 1:].ravel()
    edges = np.unique(np.sort(np.column_stack([i, j]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    i, j = edges.T
    t = y[i] != y[j]
    p = pred[i] != pred[j]
    out.update(boundary_true_edges=int(t.sum()), boundary_pred_edges=int(p.sum()))
    if t.any() or p.any():
        out["boundary_edge_F1"] = float(f1_score(t, p, zero_division=0))
    if t.any() and p.any():
        mid = (x[i] + x[j]) / 2
        a = cKDTree(mid[t]).query(mid[p])[0]
        b = cKDTree(mid[p]).query(mid[t])[0]
        out.update(
            boundary_Hausdorff=float(max(a.max(), b.max())),
            boundary_HD95=float(max(np.percentile(a, 95), np.percentile(b, 95))),
        )
    return out


def rank_reference(raw, s, seed, te, xyz, labels):
    # Independent of depth network: local regression of measured log rates, not reconstructed features.
    obs = np.log1p(raw / s[:, None])
    tree = cKDTree(xyz)
    rng = np.random.default_rng(seed)
    centers = rng.choice(te, min(LOCAL_MAX_POINTS, len(te)), replace=False)
    rows = []
    axes = []
    for i in centers:
        k = min(len(xyz), LOCAL_K * 3 if labels is not None else LOCAL_K + 1)
        dist, j = tree.query(xyz[i], k=k)
        if labels is not None and label_mask(labels[i : i + 1])[0]:
            keep = (labels[j] == labels[i]) & label_mask(labels[j])
            j = j[keep]
            dist = dist[keep]
        j = j[:LOCAL_K]
        dist = dist[:LOCAL_K]
        if len(j) < 12:
            continue
        X = xyz[j] - xyz[i]
        scale = max(float(dist[-1]), 1e-9)
        X = X / scale
        w = np.exp(-2 * (dist / scale) ** 2)
        D = np.column_stack([np.ones(len(j)), X])
        Dw = D * np.sqrt(w[:, None])
        if np.linalg.matrix_rank(Dw) < 4 or np.linalg.cond(Dw) > 1e3:
            continue
        # Local weighted regression and rough homoskedastic noise correction.
        B = np.linalg.pinv(Dw) * np.sqrt(w)[None, :]
        params = B @ obs[j]
        J = params[1:].T / scale
        _, sv, vt = np.linalg.svd(J, full_matrices=False)
        if len(sv) < 3:
            continue
        if sv[0] < 1e-10:
            continue
        rank = int(np.sum(sv / sv[0] >= RANK_RATIO))
        residual = obs[j] - D @ params
        H = D @ B
        M = np.eye(len(j)) - H
        noise_sum = float(np.sum(residual**2) / max(np.sum(M**2), 1e-9))
        cov = B[1:] @ B[1:].T / scale**2
        eig, vec = np.linalg.eigh(J.T @ J - noise_sum * cov)
        corrected = np.sqrt(np.maximum(eig[::-1], 0))
        cr = (
            int(np.sum(corrected / corrected[0] >= RANK_RATIO))
            if corrected[0] > 1e-10
            else 0
        )
        energy = float(corrected[0] ** 2 / np.sum(corrected**2)) if cr else np.nan
        rows.append(
            (
                i,
                sv[0],
                sv[1],
                sv[2],
                float(sv[0] ** 2 / np.sum(sv**2)),
                rank,
                *corrected,
                energy,
                cr,
            )
        )
        axes.append(vt[0])
    df = pd.DataFrame(
        rows,
        columns=[
            "index",
            "s1",
            "s2",
            "s3",
            "rank1_energy",
            "rank_estimate",
            "corrected_s1",
            "corrected_s2",
            "corrected_s3",
            "corrected_rank1_energy",
            "corrected_rank_estimate",
        ],
    )
    return df, np.asarray(axes).reshape(-1, 3)


def rank_metrics(ref, axes, grad):
    df = ref.copy()
    if len(df):
        df["axis_alignment_abs_cosine"] = abs(
            cosine_rows(grad[df["index"].to_numpy(int)], axes)
        )
    else:
        df["axis_alignment_abs_cosine"] = []
    det = df.corrected_rank_estimate > 0
    out = dict(
        local_rank_n=len(df),
        local_rank1_energy=nanmean(df.rank1_energy.to_numpy()),
        local_rank1_fraction=float((df.rank_estimate == 1).mean())
        if len(df)
        else np.nan,
        local_rank1_fraction_corrected=float(
            (df.loc[det, "corrected_rank_estimate"] == 1).mean()
        )
        if det.any()
        else np.nan,
        local_rank_corrected_detected_fraction=float(det.mean()) if len(df) else np.nan,
        local_rank1_energy_corrected=nanmean(df.corrected_rank1_energy.to_numpy()),
        local_gradient_axis_alignment=nanmean(df.axis_alignment_abs_cosine.to_numpy()),
    )
    return out, df


def layers(df):
    if df.region.iloc[0] == "DG":
        return df.layer.to_numpy(float)
    return df.layer.map(
        {"VISC" + v: i for i, v in enumerate(["1", "2/3", "4", "5", "6a", "6b"], 1)}
    ).to_numpy(float)


@lru_cache(None)
def dataset(g):
    x, _, df = load(g)
    atlas = df[["ap", "dv", "ml"] if g == "DG" else ["ccfx", "ccfy", "ccfz"]].to_numpy(
        float
    )
    return SimpleNamespace(name=g, x=x, layer=layers(df).astype(int), atlas=atlas)


def cor(x, y):
    x = x - x.mean()
    y = y - y.mean()
    r = np.linalg.norm(x) * np.linalg.norm(y)
    return np.dot(x, y) / r if r > 1e-11 else np.nan


@lru_cache(None)
def ref(name):
    a = dataset(name)
    x = a.atlas
    z = a.x[:, 2]
    L = a.layer
    R = np.full(len(x), np.nan)
    inside = np.zeros(len(x), bool)
    for zz in np.unique(z):
        for l in np.unique(L[z == zz]):
            i = np.flatnonzero((z == zz) & (L == l))

            def dist(k, zz=zz, i=i):
                u = x[(z == zz) & (L == k)]
                if not len(u):
                    return None
                return (
                    cKDTree(u)
                    .query(x[i], k=list(range(1, min(len(u), 3) + 1)))[0]
                    .mean(1)
                )

            lo = dist(l - 1)
            hi = dist(l + 1)
            if lo is not None and hi is not None:
                r = lo / (lo + hi)
                inside[i] = True
            elif l == 1 and hi is not None:
                r = (rankdata(-hi) - 0.5) / len(i)
            elif l == L.max() and lo is not None:
                r = (rankdata(lo) - 0.5) / len(i)
            else:
                continue
            R[i] = l - 1 + r
    return R, inside


def edges(x, ids):
    j = cKDTree(x[ids]).query(x[ids], k=4)[1][:, 1:]
    return np.unique(
        np.sort(np.c_[np.repeat(ids, 3), ids[j.ravel()]], axis=1), axis=0
    ).T


def adj(c):
    # Explicit pairs from a test cell to adjacent sections, limited by XY support.
    a = c.a
    x = a.x
    z = x[:, 2]
    ix = np.union1d(c.tr, c.te)
    zs = np.unique(z[ix])
    out = []
    for i, v in enumerate(zs):
        t = c.te[z[c.te] == v]
        if not len(t):
            continue
        for k in [i - 1, i + 1]:
            if k < 0 or k >= len(zs):
                continue
            other = ix[z[ix] == zs[k]]
            ds, j = cKDTree(x[other, :2]).query(x[t, :2], k=3)
            val = ds.mean(1) <= 0.16
            if val.any():
                out.append(np.c_[np.repeat(t[val], 3), other[j[val].ravel()]])
    if not out:
        return np.empty((2, 0), int)
    return np.unique(np.sort(np.vstack(out), axis=1), axis=0).T


def scs(labels, te, ed):
    # Eq 21 of the published GASTON article. Absent classes omitted; single class undefined.
    n = len(ed[0])
    p = np.bincount(labels[te], minlength=3) / len(te)
    if p.max() == 1:
        return np.nan
    sel = (p > 0) & (p < 1)
    u, v = labels[ed]
    J = np.bincount(u[u == v], minlength=3)
    return np.sum(((J[sel] - p[sel] ** 2 * n) / (np.sqrt(n) * p[sel] * (1 - p[sel]))))


def cross(labels, ed):
    if not ed.size:
        return np.nan
    u, v = labels[ed]
    p = (np.bincount(u, minlength=3) + np.bincount(v, minlength=3)) / (2 * len(u))
    base = p @ p
    return ((u == v).mean() - base) / (1 - base) if base < 1 else np.nan


def cuts3(d):
    v = np.sort(d)
    cc = np.quantile(v, [1 / 6, 0.5, 5 / 6])
    for it in range(300):
        cuts = (cc[1:] + cc[:-1]) / 2
        groups = np.split(v, np.searchsorted(v, cuts))
        if not min(map(len, groups)):
            return np.quantile(v, [1 / 3, 2 / 3])
        cur = np.array([u.mean() for u in groups])
        if abs(cur - cc).max() < 1e-10:
            break
        cc = cur
    return (cc[:-1] + cc[1:]) / 2


def weighted(pairs):
    q = [(v, n) for v, n in pairs if np.isfinite(v)]
    return sum(v * n for v, n in q) / sum(n for v, n in q) if q else np.nan


def geometry(a, d, parts, ed, between):
    R, inside = ref(a.name)
    L = a.layer
    labels = np.full(len(d), -1, int)
    model_score = np.zeros(500)
    rho = []
    within = []
    qcod = []
    sc = []
    valid = 0
    ni = 0
    nl = 0
    for tr, te, head, alt in parts:
        t = d[tr]
        cut = cuts3(t)
        ids = np.union1d(tr, te)
        labels[ids] = np.searchsorted(cut, d[ids])

        if len(parts) == 1:
            graph = ed
        else:
            graph = edges(a.x, te)
        sc.append((scs(labels, te, graph), len(te)))
        valid += int(np.isfinite(sc[-1][0])) * len(te)
        # Fix the direction for the within-layer score and QCOD using training anatomy only.
        j = tr[np.isfinite(R[tr])]
        sign = -1 if cor(d[j], R[j]) < 0 else 1
        i = te[np.isfinite(R[te])]
        nl += len(i)
        if len(i) > 2:
            rho.append((abs(cor(d[i], R[i])), len(i)))
        width = np.ptp(d[te])
        for l in np.unique(L[te]):
            u = te[L[te] == l]
            if len(u) >= 5 and width > 0:
                q1, q3 = np.quantile(
                    (d[u] - d[u].mean()) * (sign / width) + 1, [0.25, 0.75]
                )
                qcod.append(((q3 - q1) / (q3 + q1), len(u)))
            for zz in np.unique(a.x[u, 2]):
                v = u[(a.x[u, 2] == zz) & inside[u]]
                if len(v) >= 10:
                    score = cor(d[v] * sign, R[v])
                    within.append((score, len(v)))
                    if np.isfinite(score):
                        ni += len(v)
    return dict(
        scs=weighted(sc),
        cross=cross(labels, between) if len(parts) == 1 else np.nan,
        qcod=weighted(qcod),
        depth=weighted(rho),
        inner=weighted(within),
        scs_cells=valid,
        ref_cells=nl,
        inner_cells=ni,
        between_edges=between.shape[1] if len(parts) == 1 else 0,
    ), model_score


def support(x, te, ks):
    z = x[te[0], 2]
    l = max(ks[ks < z])
    r = min(ks[ks > z])
    ok = np.array(
        [
            cKDTree(x[x[:, 2] == u, :2]).query(x[te, :2], 3)[0].mean(1) <= 0.16
            for u in (l, r)
        ]
    ).all(0)
    return ok, (z - l) / (r - l)


class Diagnostics:
    def __init__(self, f):
        self.f = f
        x, _, df = f.data
        self.a = dataset(f.group)
        self.xyz = x[f.rows]
        self.labels = df.layer.to_numpy()[f.rows]
        self.it = np.searchsorted(f.rows, f.te)
        self.ed = edges(x, f.te)
        self.between = adj(SimpleNamespace(a=self.a, tr=f.tr, te=f.te))
        self.local = None
        if f.task == "slice":
            self.mask, self.frac = support(x, f.te, f.ks)

    def measure(self, depth, grad, dev):
        f = self.f
        ix = f.rows
        _, y, _ = f.data
        d = np.full(len(y), np.nan)
        d[ix] = depth
        rec, _ = geometry(self.a, d, [(f.tr, f.te, None, None)], self.ed, self.between)
        rec.update(
            boundary_eval(
                np.searchsorted(cuts3(d[f.tr]), depth), self.it, self.xyz, self.labels
            )
        )
        if f.task == "slice":
            n = y.sum(1)
            ok = self.mask
            rec.update(
                support=int(ok.sum()),
                share=self.frac,
                covered_N=int(n[f.te[ok]].sum()),
                covered_D=dev[ok].sum(),
            )
            if grad is not None:
                if self.local is None:
                    self.local = rank_reference(
                        y[ix],
                        n[ix] / np.median(n[f.tr]),
                        f.seed,
                        self.it,
                        self.xyz,
                        self.labels,
                    )
                local, dfr = rank_metrics(*self.local, grad)
                cos = dfr.axis_alignment_abs_cosine.to_numpy()
                rec.update(local)
                rec["local_angle_deg"] = nanmean(
                    np.degrees(np.arccos(np.clip(cos, 0, 1)))
                )
        return rec
