"""Train-only count features and single-depth regression, derived from the Week 2 implementation."""

import math
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.utils.extmath import randomized_svd
from torch import nn

DEVICE = torch.device("cpu")
HIDDEN = 20
EPOCHS, RESTARTS, LR, BATCH_SIZE = 1000, 3, 0.001, 512
GLM_EPOCHS, GLM_LR, GLM_L2 = 200, 0.03, 0.01


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def seed_torch(seed):
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def poisson_terms(y, eta):
    # Safety guard (extreme natural parameters are not silently accepted in final model).
    upper = 20.0
    # C2-like positive quadratic continuation above upper; avoids the inconsistent
    # gradient of simply clipping exp while leaving the -y*eta term unbounded.
    extra = (eta - upper).clamp(min=0.0)
    return (
        torch.exp(eta.clamp(max=upper)) * (1 + extra + 0.5 * extra.square()) - y * eta
    )


def extract_features(A, s_tr, seed, q=6):
    """Poisson GLM-PCA with exposure offsets. A contains only training cells."""
    seed_torch(seed)
    rng = np.random.default_rng(seed)
    lograte = np.log1p(A / s_tr[:, None])
    center = lograte.mean(0)
    u0, sv, vt = randomized_svd(lograte - center, n_components=q, random_state=seed)
    # Balanced initialization; initialize intercept from total counts / total exposure.
    factor = nn.Parameter(tensor(u0 * np.sqrt(sv)))
    loading = nn.Parameter(tensor(vt.T * np.sqrt(sv)))
    intercept = nn.Parameter(tensor(np.log((A.sum(0) + 0.1) / s_tr.sum())))
    opt = torch.optim.Adam([factor, loading, intercept], lr=GLM_LR)
    ta = tensor(A)
    ls = tensor(np.log(s_tr))
    trace = []
    for epoch in range(GLM_EPOCHS):
        total = 0.0
        for ids0 in np.array_split(
            rng.permutation(len(A)), math.ceil(len(A) / BATCH_SIZE)
        ):
            idx = torch.as_tensor(ids0, device=DEVICE)
            f = factor[idx]
            eta = ls[idx, None] + intercept + f @ loading.T
            loss = poisson_terms(ta[idx], eta).mean() + GLM_L2 * (
                f.square().mean() + loading.square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids0)
        trace.append(total / len(A))
    if not np.isfinite(trace).all():
        raise RuntimeError("GLM-PCA nonfinite")
    with torch.no_grad():
        V = loading.detach()
        a = intercept.detach()
        U = factor.detach().cpu().numpy()
        Vn = V.cpu().numpy()
        an = a.cpu().numpy()
    # Canonicalize on train factors: center U and rotate to right singular vectors of Uc V^T.
    mean = U.mean(0)
    Uc = U - mean
    Qu, Ru = np.linalg.qr(Uc, mode="reduced")
    Qv, Rv = np.linalg.qr(Vn, mode="reduced")
    _, _, right = np.linalg.svd(Ru @ Rv.T, full_matrices=False)
    W = Qv @ right.T
    transform = Vn.T @ W
    train_scores = Uc @ transform
    if not np.isfinite(train_scores).all():
        raise RuntimeError("Invalid training factors")
    eta_min, eta_max = np.inf, -np.inf
    for i in range(0, len(A), BATCH_SIZE):
        e = np.log(s_tr[i : i + BATCH_SIZE, None]) + an + U[i : i + BATCH_SIZE] @ Vn.T
        eta_min = min(eta_min, float(e.min()))
        eta_max = max(eta_max, float(e.max()))
    if eta_max >= 20 or eta_min <= -25:
        warnings.warn(
            "GLM-PCA natural parameter hits numerical guard; inspect feature diagnostics"
        )
    return train_scores.astype(np.float32), dict(
        center=an + mean @ Vn.T,
        loadings=W,
        raw_intercept=an,
        raw_loadings=Vn,
        raw_factor_mean=mean,
        score_transform=transform,
        objective=np.array(trace),
        eta_min=eta_min,
        eta_max=eta_max,
        feature_mode=np.array("Poisson_GLM_PCA"),
    )


class IsodepthNet(nn.Module):
    def __init__(self, q, hidden=None, input_dim=3):
        super().__init__()
        hidden = HIDDEN if hidden is None else int(hidden)
        self.depth = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.decoder = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, q),
        )

    def forward(self, x):
        d = self.depth(x)
        return self.decoder(d), d[:, 0]


def predict_network(
    model, coords, name, center=0.0, scale=1.0, halfspan=1.0, grad=False
):
    preds, ds, gs = [], [], []
    model.eval()
    for start in range(0, len(coords), BATCH_SIZE):
        t = tensor(coords[start : start + BATCH_SIZE]).requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            pred, d = model(t)
            d = (d - center) / scale
            if grad:
                gs.append(
                    (torch.autograd.grad(d.sum(), t)[0] / tensor(halfspan))
                    .detach()
                    .cpu()
                    .numpy()
                )
        preds.append(pred.detach().cpu().numpy())
        ds.append(d.detach().cpu().numpy())
    return (
        np.concatenate(preds),
        np.concatenate(ds),
        np.concatenate(gs) if grad else None,
    )


def mse(a, b):
    return float(np.mean((np.asarray(a, dtype=float) - b) ** 2))


def safe_rho(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3 or np.ptp(a[valid]) < 1e-10 or np.ptp(b[valid]) < 1e-10:
        return np.nan
    return float(spearmanr(a[valid], b[valid])[0])


def train_model(coords, U, tr, name, seed, halfspan):
    best = None
    histories = []
    runs = []
    x = tensor(coords[tr])
    y = tensor(U[tr])
    for r in range(RESTARTS):
        init_seed = seed + 1009 * r
        seed_torch(init_seed)
        rng = np.random.default_rng(init_seed)
        net = IsodepthNet(U.shape[1], input_dim=coords.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        hist = []
        run_best = None
        for epoch in range(1, EPOCHS + 1):
            net.train()
            for ii in np.array_split(
                rng.permutation(len(tr)), math.ceil(len(tr) / BATCH_SIZE)
            ):
                idx = torch.as_tensor(ii, device=DEVICE)
                pred, _ = net(x[idx])
                loss = nn.functional.mse_loss(pred, y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            # Exact train objective (selection not based on test); evaluate periodically and final.
            if epoch == 1 or epoch == EPOCHS or epoch % max(1, EPOCHS // 100) == 0:
                p, d, _ = predict_network(net, coords[tr], name)
                v = mse(p, U[tr])
                hist.append((epoch, v))
                if (
                    np.isfinite(v)
                    and np.std(d) > 1e-6
                    and (run_best is None or v < run_best[0])
                ):
                    run_best = (
                        v,
                        {
                            k: t.detach().cpu().clone()
                            for k, t in net.state_dict().items()
                        },
                        epoch,
                    )
        for e, v in hist:
            histories.append(dict(restart=r, epoch=e, train_feature_mse=v))
        if run_best is None:
            continue
        net.load_state_dict(run_best[1])
        _, dr, _ = predict_network(net, coords, name)
        runs.append((r, dr, run_best[0]))
        if best is None or run_best[0] < best[0]:
            best = (*run_best, r)
    if best is None:
        raise RuntimeError(f"{name} all restarts collapsed")
    net = IsodepthNet(U.shape[1], input_dim=coords.shape[1]).to(DEVICE)
    net.load_state_dict(best[1])
    _, raw, _ = predict_network(net, coords, name)
    center = float(raw[tr].mean())
    scale = float(raw[tr].std())
    pred, d, grad = predict_network(net, coords, name, center, scale, halfspan, True)
    stability = [abs(safe_rho(d[tr], dr[tr])) for r, dr, _ in runs if r != best[3]]
    return (
        net,
        pred,
        d,
        grad,
        dict(
            depth_center=center,
            depth_scale=scale,
            selected_restart=best[3],
            selected_epoch=best[2],
            train_feature_mse=best[0],
            restart_abs_spearman_train=float(np.nanmean(stability))
            if stability and np.isfinite(stability).any()
            else np.nan,
            successful_restarts=len(runs),
        ),
        pd.DataFrame(histories),
        runs,
    )
