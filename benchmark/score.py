"""Keep measured panel exposure fixed and predict cell-level expected counts."""

import numpy as np
import torch
from scipy.special import xlogy

from src import network, segments

from .design import LEGACY, coordinates
from .geometry import layers
from .models import restore


def dev(y, mu):
    return 2 * (xlogy(y, y / mu) - y + mu)


def load_state(archive, m, s):
    prefix = f"{m}/{s}/"
    return {k[len(prefix) :]: archive[k] for k in archive.files if k.startswith(prefix)}


def evaluate(f, m, s, w, diagnostics=None, export=None):
    _, y, df = f.data
    tr = f.tr
    te = f.te
    ix = f.rows
    u, scale = coordinates(f, m, s)
    net = restore(m, u.shape[1], w)
    old = m in LEGACY
    obs = y[te].astype(float)
    n = y[te].sum(1)
    N = n.sum()
    clips = 0
    grad = None
    if old:

        def infer(a, gradient=False):
            return network.predict_network(
                net,
                a,
                m,
                float(w["depth_center"]),
                float(w["depth_scale"]),
                scale,
                gradient,
            )[1:]

        def predict(d):
            lab = segments.segment_labels(d, w["cuts"])
            mu, clips = segments.expression_predict(
                d, lab, n / float(w["scale"]), w["alpha"], w["beta"]
            )
            return np.maximum(mu, 1e-12), clips

        depth, grad = infer(
            u[ix], diagnostics is not None and m in ("old_M0", "old_M3")
        )
        if m == "old_M0" and grad is not None:
            grad[:, 2] = 0
        d = depth[np.searchsorted(ix, te)]
        dt = depth[np.searchsorted(ix, tr)]
        assert np.array_equal(
            np.bincount(segments.segment_labels(dt, w["cuts"]), minlength=3), w["sizes"]
        )
        mu, clips = predict(d)
        cell = dev(obs, mu).sum(1)
        comp = dev(obs, mu / mu.sum(1)[:, None] * n[:, None]).sum()
    else:

        @torch.no_grad()
        def logp(a):
            return (
                torch.cat([net(t) for t in torch.as_tensor(a).split(1024)])
                .numpy()
                .astype(float)
            )

        lp = logp(u[te])
        mu = np.exp(lp) * n[:, None]
        with torch.no_grad():
            d = net.depth(torch.tensor(u[te])).numpy().ravel()
            dt = net.depth(torch.tensor(u[tr])).numpy().ravel()
        a = torch.tensor(u[ix], requires_grad=m == "S1")
        v = net.depth(a)[:, 0]
        depth = v.detach().numpy()
        if m == "S1" and diagnostics is not None:
            grad = torch.autograd.grad(v.sum(), a)[0].numpy().astype(float) / scale
        cell = 2 * (xlogy(obs, obs) - obs * (lp + np.log(n[:, None])) - obs + mu).sum(1)
        comp = cell.sum()
    assert mu.shape == obs.shape and np.isfinite(cell).all()
    rec = dict(
        sampling=f.sampling,
        case=f.case,
        group=f.group,
        task=f.task,
        fold=f.fold,
        model=m,
        seed=s,
        ntrain=len(tr),
        ntest=len(te),
        N=N,
        D=cell.sum(),
        DN=cell.sum() / N,
        DN_comp=comp / N,
        abs_rho=abs(network.safe_rho(d, layers(df)[te])),
        outside=((d < dt.min()) | (d > dt.max())).mean(),
        scopes=1,
        clips=clips,
        success_restarts=int(w["successful_restarts"]) if old else 0,
    )
    if f.task == "slice" and m.removeprefix("old_") in ("M2", "Shuffle"):
        a = u[te].copy()
        assert not a[:, 2:].any()
        avg = np.zeros_like(mu)
        for j in range(2, a.shape[1]):
            a[:, j] = 1
            avg += predict(infer(a)[0])[0] if old else np.exp(logp(a)) * n[:, None]
            a[:, j] = 0
        rec["avgID"] = dev(obs, avg / (a.shape[1] - 2)).sum() / N
    if diagnostics is not None:
        rec.update(diagnostics.measure(depth, grad, cell))
    if export is not None:
        np.savez_compressed(export, rows=te, expected=mu, isodepth=d, deviance=cell)
    return rec
