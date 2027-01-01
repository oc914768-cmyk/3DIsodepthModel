"""Run with python -m unittest discover -s tests from repository root."""

import itertools
import unittest
import numpy as np
import pandas as pd
from run import verify
from src import design as ds, experiment as exp, metrics, segments


class Study(unittest.TestCase):
    def test_pairs(self):
        df = verify()
        self.assertEqual(len(df), 22)
        summary = metrics.aggregate(df)
        pd.testing.assert_frame_equal(
            summary, pd.read_csv(ds.ROOT / "reference/summary.csv"), check_exact=False
        )
        self.assertEqual(summary.query("scope=='all'").M3_wins.sum(), 9)
        self.assertEqual(summary.query("scope=='bilateral'").folds.sum(), 10)
        with self.assertRaises(AssertionError):
            metrics.compare(df.iloc[1:])

    def test_geometry(self):
        for case in ds.cases():
            x, _, _, tr, te, rank, _ = ds.split(case)
            z, _, _ = ds.inputs(x, tr, rank)
            np.testing.assert_array_equal(z["M3"][:, :2], z["M2"][:, :2])
            self.assertFalse(np.intersect1d(x[tr, 2], x[te, 2]).size)
            for model in z:
                coord = z[model][:, 2]
                u = (coord - coord.min()) / np.ptp(coord)
                expected = (
                    rank / rank.max()
                    if model == "M2"
                    else (x[:, 2] - x[:, 2].min()) / np.ptp(x[:, 2])
                )
                np.testing.assert_allclose(u, expected, atol=2e-7)
            if case == "DG_slice_0":
                self.assertFalse(ds.coverage(x, rank, te).any())

    def test_sampling(self):
        for group, total in [("DG", 6217), ("D7", 1860), ("D8", 2342)]:
            x, _ = ds.load(group)
            z = np.unique(x[:, 2])
            selected = z[ds.KEEP[group]]
            self.assertEqual(np.isin(x[:, 2], selected).sum(), total)
            if group in ("D7", "D8"):

                def corr(v):
                    return np.corrcoef(v, np.arange(5))[0, 1]

                self.assertAlmostEqual(
                    corr(selected), min(map(corr, itertools.combinations(z, 5)))
                )

    def test_deviance(self):
        np.testing.assert_allclose(
            exp.deviance([[0, 2]], np.array([[3.0, 2.0]])), [[6, 0]]
        )
        d = np.repeat(np.arange(3), 40).astype(float) + np.tile(np.arange(40) / 100, 3)
        u = np.column_stack([d, d**2])
        cuts, _, _ = segments.segment_dp(d, u, 3)
        self.assertTrue((np.bincount(segments.segment_labels(d, cuts)) >= 30).all())

    def test_checkpoints(self):
        scores = pd.DataFrame(
            [
                exp.score(case, m, ds.ROOT / "reference/weights")
                for case in ds.cases()
                for m in ["M2", "M3"]
            ]
        )
        metrics.compare(scores)


if __name__ == "__main__":
    unittest.main()
