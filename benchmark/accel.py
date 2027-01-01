"""Optional CPU ATen backend used to refit the uneven two-stage checkpoints."""

import os
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import network as C


def build(target):
    root = Path(torch.__file__).parent
    source = Path(__file__).with_name("fast.cpp")
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O1",
            "-fPIC",
            "-shared",
            "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
            str(source),
            "-o",
            str(target),
            "-I" + str(root / "include"),
            "-L" + str(root / "lib"),
            "-Wl,-rpath," + str(root / "lib"),
            "-ltorch_cpu",
            "-lc10",
        ],
        check=True,
    )


import ctypes as ct


@lru_cache(None)
def lib(path):
    L = ct.CDLL(str(path.resolve()))
    I, V = ct.c_int, ct.c_void_p
    L.make_state.argtypes = [I, I, V, V, V, I]
    L.make_state.restype = V
    L.free_state.argtypes = [V]
    L.free_state.restype = None
    L.advance.argtypes = [V, V, I]
    L.advance.restype = None
    return L


def fitnet(coords, U, name, seed, path):
    epochs, restarts = C.EPOCHS, C.RESTARTS
    assert C.HIDDEN == 20 and C.BATCH_SIZE == 512 and C.LR == 0.001
    assert len(coords) == len(U) > 0 and U.shape[1] == 6
    tr = np.arange(len(U))
    X = np.ascontiguousarray(coords, dtype="f4").copy()
    Y = np.ascontiguousarray(U, dtype="f4")
    chosen = None
    traces = []
    times = []
    best_losses = []
    wins = []
    t0 = time.time()
    for r in range(restarts):
        init_seed = seed + 1009 * r
        C.seed_torch(init_seed)
        rng = np.random.default_rng(init_seed)
        net = C.IsodepthNet(6, input_dim=X.shape[1])
        flat = nn.utils.parameters_to_vector(net.parameters()).detach()
        nn.utils.vector_to_parameters(flat, net.parameters())
        L = lib(path)
        st = L.make_state(
            len(tr),
            X.shape[1],
            X.ctypes.data,
            Y.ctypes.data,
            flat.data_ptr(),
            flat.numel(),
        )
        b = None
        prev = 0
        try:
            for e in [1] + list(
                range(max(1, epochs // 100), epochs + 1, max(1, epochs // 100))
            ):
                if e <= prev:
                    continue
                perm = np.stack([rng.permutation(len(tr)) for _ in range(e - prev)])
                L.advance(st, perm.ctypes.data, e - prev)
                prev = e
                pred, d, _ = C.predict_network(net, coords, name)
                v = C.mse(pred, U)
                traces.append((r, e, v))
                if np.isfinite(v) and np.std(d) > 1e-6 and (b is None or v < b[0]):
                    b = (v, flat.clone(), e, r)
        finally:
            L.free_state(st)
        times.append(time.time() - t0)
        if b is None:
            continue
        best_losses.append(b[0])
        wins.append(b[2])
        if chosen is None or b[0] < chosen[0]:
            chosen = b
    if chosen is None:
        raise ValueError("All restarts failed")
    v, params, e, r = chosen
    nn.utils.vector_to_parameters(params, net.parameters())
    pred, d, _ = C.predict_network(net, coords, name)
    assert C.mse(pred, U) == v and np.std(d) > 1e-6
    info = dict(
        selected_epoch=e,
        selected_restart=r,
        train_feature_mse=v,
        successful_restarts=len(wins),
        best_losses=best_losses,
        best_epochs=wins,
        seconds=times[-1],
        curve=traces,
        depth_center=float(d.mean()),
        depth_scale=float(d.std()),
    )
    return net, info
