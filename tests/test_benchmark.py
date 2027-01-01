"""Regression checks for sampling, categorical controls, pooling and numeric checkpoints."""

import unittest

import numpy as np
import torch

from benchmark.design import (
    COUNT,
    LEGACY,
    ROOT,
    coordinates,
    folds,
    reconstruct,
    z_permutation,
)
from benchmark.geometry import Diagnostics
from benchmark.models import Counts
from benchmark.report import KEY, reference, verify
from benchmark.score import evaluate, load_state
from src import network


class BenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folds = list(folds())
        cls.ref = reference().set_index(KEY)

    def test_masks_and_jobs(self):
        self.assertEqual(len(self.folds), 63)
        jobs = []
        for f in self.folds:
            tr, te = reconstruct(f)
            np.testing.assert_array_equal(tr, f.tr)
            np.testing.assert_array_equal(te, f.te)
            for m, s in f.jobs():
                jobs.append((f.sampling, f.case, m, s))
        self.assertCountEqual(jobs, self.ref.index.to_list())
        self.assertEqual(len(jobs), 1282)

    def test_continuous_and_categorical_controls(self):
        for f in self.folds:

            def c(m):
                return coordinates(f, m, f.seed)[0]

            self.assertFalse(c("old_M0")[:, 2].any())
            rank = c("old_Equal")
            z = c("old_M3")
            np.testing.assert_array_equal(rank[:, :2], z[:, :2])
            ordered = np.unique(rank[f.rows, 2])
            self.assertEqual(len(ordered), len(f.ks))
            np.testing.assert_allclose(np.diff(ordered), np.diff(ordered)[0], atol=1e-6)
            np.testing.assert_allclose(
                ordered[[0, -1]], np.unique(z[f.rows, 2])[[0, -1]]
            )
            np.testing.assert_array_equal(
                np.unique(c("Ordinal")[f.rows, 2]), np.arange(1, len(f.ks) + 1)
            )
            for prefix in ("old_", ""):
                one = c(prefix + "M2")[:, 2:]
                shuffle = c(prefix + "Shuffle")[:, 2:]
                self.assertFalse(np.array_equal(one[f.tr], shuffle[f.tr]))
                np.testing.assert_array_equal(one[f.tr].sum(1), 1)
                np.testing.assert_array_equal(one[f.te].sum(1), int(f.task != "slice"))
                np.testing.assert_array_equal(one[f.te].sum(1), shuffle[f.te].sum(1))
                self.assertTrue((one[f.tr].sum(0) > 0).all())
            if f.task == "slice":
                with self.assertRaises(ValueError):
                    z_permutation(f, 17)
            else:
                self.assertFalse((z_permutation(f, 17) == np.arange(len(f.ks))).any())

    def test_s1_cosine(self):
        torch.manual_seed(17)
        model = Counts(3, True)
        u = torch.tensor([[1.0, 2.0, z] for z in (0, 0.5, 1)])
        a, b, c = model.depth(u)
        torch.testing.assert_close((a + c) / 2, b)
        torch.testing.assert_close(model(u).exp().sum(1), torch.ones(3))

    def test_all_variant_scores(self):
        for f in self.folds:
            if (f.sampling, f.case) not in [
                ("uneven", "D7_slice_0"),
                ("original", "D8_cell20_0"),
            ]:
                continue
            diag = Diagnostics(f) if f.sampling == "uneven" else None
            with np.load(ROOT / "checkpoints" / f.sampling / (f.case + ".npz")) as data:
                for m, s in f.jobs():
                    row = evaluate(f, m, s, load_state(data, m, s), diag)
                    expected = self.ref.loc[f.sampling, f.case, m, s]
                    for col in [
                        "DN",
                        "DN_comp",
                        "abs_rho",
                        "depth",
                        "boundary_HD95",
                        "covered_D",
                        "avgID",
                    ]:
                        np.testing.assert_allclose(
                            row.get(col, np.nan),
                            expected[col],
                            rtol=3e-6,
                            atol=5e-6,
                            equal_nan=True,
                        )

    def test_legacy_input_dimensions(self):
        f = next(
            f for f in self.folds if f.sampling == "uneven" and f.case == "D7_slice_0"
        )
        for m in LEGACY + COUNT:
            if m.endswith("ZPerm"):
                continue
            u, scale = coordinates(f, m, f.seed)
            if m in LEGACY:
                self.assertEqual(u.shape[1], len(scale))
                net = network.IsodepthNet(6, input_dim=u.shape[1])
                _, _, grad = network.predict_network(
                    net, u[f.te], m, halfspan=scale, grad=True
                )
                self.assertEqual(grad.shape, u[f.te].shape)

    def test_tables_and_original_pair(self):
        verify()
