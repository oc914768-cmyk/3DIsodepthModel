"""Pool deviances over molecules within each group, with paired folds."""

import numpy as np
import pandas as pd

from .design import ROOT


def compare(df):
    reference = (
        pd.read_csv(ROOT / "reference/folds.csv")
        .set_index(["case", "model"])
        .sort_index()
    )
    observed = df.set_index(["case", "model"]).sort_index()
    assert observed.index.is_unique
    expected = reference.loc[reference.index.get_level_values(0).isin(df.case)]
    pd.testing.assert_index_equal(observed.index, expected.index)
    for key in ["seed", "ntrain", "ntest", "N", "clips", "support", "covered_N"]:
        np.testing.assert_array_equal(observed[key], expected[key], err_msg=key)
    for key in ["DN", "D", "normalized_DN", "covered_D"]:
        np.testing.assert_allclose(
            observed[key], expected[key], rtol=1e-8, atol=1e-10, err_msg=key
        )


def aggregate(df):
    tables = []
    for group, sub in df.groupby(df.case.str.split("_").str[0], sort=False):
        m2, m3 = [
            sub[sub.model == m].set_index("case").sort_index() for m in ("M2", "M3")
        ]
        assert m2.index.is_unique and len(m2) > 0 and len(sub) == 2 * len(m2)
        pd.testing.assert_frame_equal(
            m2[["seed", "N", "covered_N", "ntest", "support"]],
            m3[["seed", "N", "covered_N", "ntest", "support"]],
        )
        np.testing.assert_allclose(sub.D / sub.N, sub.DN, rtol=1e-11)
        for scope, n, d in [("all", "N", "D"), ("bilateral", "covered_N", "covered_D")]:
            valid = m2[n] > 0
            total = m2[n].sum()
            if not total:
                continue
            a = m2.loc[valid, d].sum() / total
            b = m3.loc[valid, d].sum() / total
            tables.append(
                dict(
                    group=group,
                    scope=scope,
                    folds=sum(valid),
                    cells=m2["ntest" if scope == "all" else "support"].sum(),
                    N=total,
                    M2=a,
                    M3=b,
                    gain_pct=100 * (1 - b / a),
                    M3_wins=sum((m3[d] < m2[d]) & valid),
                )
            )
    return (
        pd.DataFrame(tables)
        .sort_values(["scope", "group"], ascending=[True, False])
        .reset_index(drop=True)
    )
