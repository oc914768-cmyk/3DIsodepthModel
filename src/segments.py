"""Fit three depth intervals and within-interval count models."""

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

P, MIN_SEGMENT_CELLS, DP_BINS = 3, 30, 200
DP_CANDIDATES = "equal_width"
SLOPE_P_THRESHOLD = 0.1


def segment_dp(d, U, P, bins=DP_BINS, min_cells=MIN_SEGMENT_CELLS):
    d = np.asarray(d, float)
    U = np.asarray(U, float)
    order = np.argsort(d, kind="stable")
    x = d[order]
    y = U[order]
    n = len(x)
    valid = np.flatnonzero(np.diff(x) > 1e-10) + 1
    if DP_CANDIDATES == "equal_width":
        edges = np.linspace(x[0], x[-1], bins + 1)[1:-1]
        proposed = np.unique(np.searchsorted(x, edges, side="left"))
        valid = np.intersect1d(valid, proposed)
    elif len(valid) > 3000:
        raise MemoryError("精确 DP 候选过多，请使用 equal_width 或更小 ROI")
    pos = np.r_[0, valid, n]
    B = len(pos)

    def csum(a):
        return np.concatenate(
            [np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0
        )[pos]

    sx, sxx, sy, sxy, syy = (
        csum(x),
        csum(x * x),
        csum(y),
        csum(x[:, None] * y),
        csum((y * y).sum(1)),
    )
    cost = np.full((B, B), np.inf)
    for j in range(1, B):
        i = np.arange(j)
        cnt = pos[j] - pos[i]
        dx = sx[j] - sx[i]
        dy = sy[j] - sy[i]
        xx = sxx[j] - sxx[i] - dx * dx / cnt
        xy = sxy[j] - sxy[i] - dx[:, None] * dy / cnt[:, None]
        yy = syy[j] - syy[i] - (dy * dy).sum(1) / cnt
        ok = (cnt >= min_cells) & (xx > 1e-10)
        cost[i[ok], j] = np.maximum(yy[ok] - (xy[ok] ** 2).sum(1) / xx[ok], 0)
    dp = np.full((P + 1, B), np.inf)
    parent = np.full((P + 1, B), -1, int)
    dp[0, 0] = 0
    for p in range(1, P + 1):
        for j in range(1, B):
            v = dp[p - 1, :j] + cost[:j, j]
            k = int(np.argmin(v))
            dp[p, j] = v[k]
            parent[p, j] = k
    if not np.isfinite(dp[P, -1]):
        raise RuntimeError("DP 无可行分区：深度塌缩、P 过大或 MIN_SEGMENT_CELLS 过高")
    j = B - 1
    cutpos = []
    for p in range(P, 0, -1):
        j = parent[p, j]
        if p > 1:
            cutpos.append(pos[j])
    cutpos = np.array(sorted(cutpos))
    cuts = x[cutpos - 1] + (x[cutpos] - x[cutpos - 1]) / 2
    return cuts, float(dp[P, -1]), len(valid)


def segment_labels(d, cuts):
    return np.searchsorted(cuts, d, side="right")


def bh(p):
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    order = ix[np.argsort(p[ix])]
    n = len(order)
    if n:
        q[order] = np.minimum(
            1, np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
        )
    return q


def fit_gene_segments(d, raw, s, lab):
    G = raw.shape[1]
    alpha = np.zeros((P, G))
    beta = alpha.copy()
    null = alpha.copy()
    pval = np.full_like(alpha, np.nan)
    bounded = np.zeros_like(alpha, bool)
    zero = bounded.copy()
    for p in range(P):
        sel = lab == p
        x = np.asarray(d[sel], float)
        y = np.asarray(raw[sel], float)
        ex = np.asarray(s[sel], float)
        sumy = y.sum(0)
        ok = sumy > 0
        zero[p] = ~ok
        null[p] = np.log(np.maximum(sumy, 1e-8) / ex.sum())
        alpha[p] = null[p]
        if not ok.any():
            continue
        # Conditional on total count, score equation E_beta[d] = sum(d*y)/sum(y).
        # Chunk genes to bound memory; solve monotone equation by bisection.
        log_s = np.log(ex)
        target = (x @ y[:, ok]) / sumy[ok]
        good = np.flatnonzero(ok)
        for start in range(0, len(good), 64):
            ix = good[start : start + 64]
            t = target[start : start + 64]
            lo = np.full(len(ix), -30.0)
            hi = -lo

            def moment(b):
                z = log_s[:, None] + x[:, None] * b
                z -= logsumexp(z, axis=0)
                return x @ np.exp(z)

            bounded[p, ix] = (t <= moment(lo)) | (t >= moment(hi))
            for _ in range(40):
                mid = (lo + hi) / 2
                move = moment(mid) < t
                lo = np.where(move, mid, lo)
                hi = np.where(move, hi, mid)
            b = (lo + hi) / 2
            a = np.log(sumy[ix]) - logsumexp(log_s[:, None] + x[:, None] * b, axis=0)
            alpha[p, ix] = a
            beta[p, ix] = b
            ll_gain = (a - null[p, ix]) * sumy[ix] + b * (x @ y[:, ix])
            pval[p, ix] = chi2.sf(np.maximum(2 * ll_gain, 0), 1)
    return alpha, beta, null, pval, bh(pval.ravel()).reshape(pval.shape), bounded, zero


def select_slopes(a, b, a0, pval, zero):
    chosen = np.isfinite(pval) & (pval < SLOPE_P_THRESHOLD) & ~zero
    return np.where(chosen, a, a0), np.where(chosen, b, 0.0), chosen


def expression_predict(d, lab, s, a, b):
    eta = a[lab] + b[lab] * d[:, None] + np.log(s[:, None])
    clipped = int(np.count_nonzero((eta > 30) | (eta < -30)))
    return np.exp(np.clip(eta, -30, 30)), clipped
