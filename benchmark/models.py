"""Training and numeric checkpoint loading. The archived encoders use one scalar depth."""

import numpy as np
import torch
from torch import nn

from src import network as legacy
from src import segments

from .design import LEGACY, ROOT, coordinates


class Counts(nn.Module):
    """One cosine plus a constant for S1, unrestricted input MLP for the count controls."""

    def __init__(self, width, s1):
        super().__init__()
        self.s1 = s1
        self.enc = nn.Sequential(
            nn.Linear(2 if s1 else width, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2 if s1 else 1),
        )
        self.dec = nn.ModuleList(
            [nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 500, bias=False))]
        )
        self.alpha = nn.Parameter(torch.zeros(500))
        if s1:
            self.register_buffer("freq", torch.arange(2) * torch.pi)

    def depth(self, x):
        if not self.s1:
            return self.enc(x)
        h = self.enc(x[:, :2])
        return (h.view(-1, 1, 2) * torch.cos(x[:, 2:3] * self.freq)[:, None, :]).sum(2)

    def forward(self, x):
        return torch.log_softmax(self.alpha + self.dec[0](self.depth(x)), 1)


def state(net):
    return {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}


def fit_counts(f, m, s):
    xx, _ = coordinates(f, m, s)
    tr = f.tr
    y = f.data[1][tr]
    u = torch.tensor(xx[tr])
    Y = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(s)
    net = Counts(u.shape[1], m == "S1")
    z = y.sum(0) + 0.5
    with torch.no_grad():
        net.alpha.copy_(torch.tensor(np.log(z / z.sum()), dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=0.003, foreach=False)
    T = 1500
    B = 512
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T, eta_min=0.0003)
    gen = torch.Generator().manual_seed(s + 300)
    ids = torch.randint(len(tr), (T, B), generator=gen)
    denom = B * float(y.sum(1).mean())
    curve = []
    for j, b in enumerate(ids):
        opt.zero_grad(set_to_none=True)
        lp = net(u.index_select(0, b))
        loss = -(lp * Y.index_select(0, b)).sum() / denom
        loss.backward()
        opt.step()
        sch.step()
        if (j + 1) % 100 == 0 or j == 0:
            curve.append(float(loss.detach()))
    assert np.isfinite(curve).all()
    return dict(state(net), curve=np.asarray(curve))


def features(f, frozen=False):
    if frozen:
        with np.load(
            ROOT / "features" / f.sampling / (f.case + ".npz"), allow_pickle=False
        ) as data:
            a = dict(data)
        np.testing.assert_array_equal(a["tr"], f.tr)
        assert a["seed"] == f.seed
        np.testing.assert_array_equal(np.sort(a["order"]), np.arange(500))
        assert a["U"].shape == (len(f.tr), 6) and np.isfinite(a["U"]).all()
        assert a["scale"] == np.median(f.data[1][f.tr].sum(1))
        return a
    y = f.data[1][f.tr]
    n = y.sum(1)
    exposure = np.median(n)
    ex = n / exposure
    mat = np.log1p(y.astype(float) / ex[:, None])
    var = np.maximum((mat**2).mean(0) - mat.mean(0) ** 2, 0)
    order = np.argsort(-var, kind="stable")
    u, info = legacy.extract_features(y[:, order].astype("f4"), ex, f.seed)
    offset = u.mean(0)
    std = np.maximum(u.std(0), 1e-6)
    return dict(
        U=(u - offset) / std,
        order=order,
        scale=exposure,
        feature_offset=offset,
        feature_scale=std,
        tr=f.tr,
        seed=f.seed,
        **info,
    )


def fit_legacy(f, m, s, feature, backend=None):
    x, scale = coordinates(f, m, s)
    tr = f.tr
    order = feature["order"]
    rev = order.argsort()
    U = feature["U"]
    y = f.data[1][tr]
    exposure = feature["scale"]
    ex = y.sum(1) / exposure
    if backend is not None:
        from .accel import fitnet

        net, meta = fitnet(x[tr], U, m, s, backend)
        curve = np.asarray(meta.pop("curve"))
    else:
        net, _, _, _, meta, hist, _ = legacy.train_model(
            x[tr], U, np.arange(len(tr)), m, s, scale
        )
        curve = hist.to_numpy()
    d = legacy.predict_network(
        net, x[f.rows], m, meta["depth_center"], meta["depth_scale"]
    )[1][np.searchsorted(f.rows, tr)]
    cuts, _, _ = segments.segment_dp(d, U, segments.P)
    lab = segments.segment_labels(d, cuts)
    sizes = np.bincount(lab, minlength=segments.P)
    assert sizes.min() >= segments.MIN_SEGMENT_CELLS
    aa, bb, a0, p, _, bounded, zero = segments.fit_gene_segments(
        d, y[:, order], ex, lab
    )
    alpha, beta, selected = segments.select_slopes(aa, bb, a0, p, zero)
    return dict(
        state(net),
        **meta,
        curve=curve,
        cuts=cuts,
        sizes=sizes,
        alpha=alpha[:, rev],
        beta=beta[:, rev],
        p=p[:, rev],
        selected=selected[:, rev],
        bounded=bounded[:, rev],
        zero=zero[:, rev],
        scale=exposure,
    )


def restore(m, width, w):
    net = (
        legacy.IsodepthNet(6, input_dim=width)
        if m in LEGACY
        else Counts(width, m == "S1")
    )
    net.load_state_dict(
        {k: torch.as_tensor(w[k]) for k in net.state_dict()}, strict=True
    )
    return net.eval()
