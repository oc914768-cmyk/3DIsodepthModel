"""One paired fold. Store sufficient statistics and models to rescore without training."""

import numpy as np
import torch
from scipy.special import xlogy

from . import design as ds
from . import network as net
from . import segments as seg


def deviance(y, mu):
    y = np.asarray(y, float)
    assert np.isfinite(mu).all() and (mu > 0).all()
    return 2 * (xlogy(y, y / mu) - y + mu)


def score(case, model, folder, export=False):
    x, a, rows, tr, te, rank, seed = ds.split(case)
    f = folder / case
    with np.load(f / f"{model}.npz") as data:
        params = dict(data)
    assert np.array_equal(params["test_rows"], rows[te]) and np.array_equal(
        params["train_rows"], rows[tr]
    )
    assert np.array_equal(params["genes"], a["genes"])
    coords, center, scale = ds.inputs(x, tr, rank)
    assert np.array_equal(center, params["center"]) and np.array_equal(
        scale, params["scale"]
    )
    torch.manual_seed(seed)
    nn = net.IsodepthNet(6)
    nn.load_state_dict(
        {k[4:]: torch.from_numpy(v) for k, v in params.items() if k.startswith("net_")}
    )
    d = net.predict_network(
        nn,
        coords[model],
        model,
        params["depth_center"].item(),
        params["depth_scale"].item(),
    )[1]
    lab = seg.segment_labels(d, params["cuts"])
    assert np.array_equal(np.bincount(lab[tr]), params["sizes"])
    y = a["Y"][rows[te]]
    n = y.sum(1)
    mu, clips = seg.expression_predict(
        d[te], lab[te], n / params["exposure"], params["alpha"], params["beta"]
    )
    mu = np.maximum(mu, 1e-12)
    ok = ds.coverage(x, rank, te)
    cell = deviance(y, mu).sum(1)
    normalized = deviance(y, mu / mu.sum(1)[:, None] * n[:, None]).sum(1)
    if export:
        np.savez_compressed(
            f / f"{model}_predictions.npz",
            mu=mu,
            depth=d[te],
            ids=a["ids"][rows[te]],
            genes=a["genes"],
            D=cell,
            covered=ok,
        )
    return dict(
        case=case,
        model=model,
        seed=seed,
        ntrain=len(tr),
        ntest=len(te),
        N=n.sum(),
        D=cell.sum(),
        DN=cell.sum() / n.sum(),
        normalized_DN=normalized.sum() / n.sum(),
        clips=clips,
        support=ok.sum(),
        covered_N=n[ok].sum(),
        covered_D=cell[ok].sum(),
    )


def train(case, folder):
    x, a, rows, tr, te, rank, seed = ds.split(case)
    f = folder / case
    f.mkdir()
    y = a["Y"][rows[tr]]
    totals = y.sum(1)
    exposure = np.median(totals)
    ex = totals / exposure
    mat = np.log1p(y.astype(float) / ex[:, None])
    var = np.maximum((mat**2).mean(0) - mat.mean(0) ** 2, 0)
    order = np.argsort(-var, kind="stable")
    rev = order.argsort()
    u, info = net.extract_features(y[:, order].astype("f4"), ex, seed)
    offset = u.mean(0)
    std = np.maximum(u.std(0), 1e-6)
    U = (u - offset) / std
    np.savez_compressed(
        f / "features.npz",
        **info,
        order=order,
        U=U,
        offset=offset,
        std=std,
        rows=rows[tr],
    )
    coords, center, scale = ds.inputs(x, tr, rank)
    for model, z in coords.items():
        nn, _, _, _, meta, curve, _ = net.train_model(
            z[tr], U, np.arange(len(tr)), model, seed, scale
        )
        curve.to_csv(f / f"{model}_training.csv", index=False)
        dt = net.predict_network(
            nn, z, model, meta["depth_center"], meta["depth_scale"]
        )[1][tr]
        cuts, cost, _ = seg.segment_dp(dt, U, seg.P)
        lab = seg.segment_labels(dt, cuts)
        sizes = np.bincount(lab, minlength=seg.P)
        assert sizes.min() >= seg.MIN_SEGMENT_CELLS
        aa, bb, a0, p, _, bounded, zero = seg.fit_gene_segments(
            dt, y[:, order], ex, lab
        )
        alpha, beta, selected = seg.select_slopes(aa, bb, a0, p, zero)
        weights = {"net_" + k: v.detach().numpy() for k, v in nn.state_dict().items()}
        np.savez_compressed(
            f / f"{model}.npz",
            **weights,
            **meta,
            seed=seed,
            center=center,
            scale=scale,
            cuts=cuts,
            cost=cost,
            sizes=sizes,
            train_rows=rows[tr],
            test_rows=rows[te],
            genes=a["genes"],
            exposure=exposure,
            alpha=alpha[:, rev],
            beta=beta[:, rev],
            p=p[:, rev],
            selected=selected[:, rev],
            bounded=bounded[:, rev],
            zero=zero[:, rev],
        )
