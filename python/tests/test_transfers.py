"""Model with volume transfers: brute force on small instances, exact linearisation, and no change without transfers."""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
import generate_synthetic  # noqa: E402
from pricing_ref import exact, model, montecarlo  # noqa: E402

DATA = os.path.join(ROOT, "data", "synthetic")


def tiny(seed, G=4, S=6):
    """One region, G groups with S scenarios (scenario 0 = no change), transfers of both signs between every
    pair of groups and to one non-optimised category, group 0 protects its value share."""
    rng = np.random.default_rng(seed)
    R, A, V, M, SIG, links, ext_V = [], [], [], [], [], [], []
    for g in range(G):
        dp = np.r_[0.0, rng.uniform(0, 0.10, S - 1)]
        vol = rng.uniform(5, 15) * (1 + dp) ** rng.uniform(-2.0, -0.5, S)
        rev = 10 * (1 + dp) * vol
        sig = np.r_[0.5, rng.uniform(0.45, 0.55, S - 1)]
        R.append(rev.tolist()); A.append((dp * rev).tolist()); V.append(vol.tolist())
        M.append((rev / sig).tolist()); SIG.append(sig.tolist())
        for h in range(G):
            if h != g:
                links.append((g, h, np.r_[0.0, rng.uniform(-0.6, 0.2, S - 1)].tolist()))
        ext_V.append(np.r_[0.0, rng.uniform(-0.5, 0.05, S - 1)].tolist())
    return model.Model(groups=[("R01", f"C{g:02d}") for g in range(G)], categories=[f"C{g:02d}" for g in range(G)],
                       regions=["R01"], R=R, A=A, V=V, M=M, SIG=SIG, L=[[0.0] * S] * G, n_scen=[S] * G, x0=[0] * G,
                       sig_base=[0.5] * G, R_base=[r[0] for r in R], priority=[0], links=links, ext_V=ext_V,
                       ext_R=[[9.0 * v for v in e] for e in ext_V])


def brute_force(m, w):
    best = None
    for x in itertools.product(*[range(n) for n in m.n_scen]):
        t = model.describe(m, x, w, transfers=True)["transfers"]
        if t["feasible"] and (best is None or t["revenue"] > best[0]):
            best = (t["revenue"], list(x))
    return best


@pytest.mark.parametrize("seed", range(10))
def test_milp_with_transfers_matches_brute_force(seed):
    m = tiny(seed)
    for w in (0.0, 1.0, 2.0, 3.0, 5.0, 9.0):
        bf = brute_force(m, w)
        r = exact.solve(m, w, transfers=True)
        if bf is None:
            assert r["status"] == "infeasible", (seed, w)
            continue
        assert r["status"] == "optimal", (seed, w)
        assert r["transfers"]["revenue"] == pytest.approx(bf[0], rel=1e-9), (seed, w)
        assert r["x"] == bf[1], (seed, w)
        assert r["linearization_gap"] <= 1e-6


def test_linearisation_is_exact_on_synthetic_data():
    m = model.load(DATA)
    r = exact.solve(m, 3, 0.06, transfers=True)
    assert r["status"] == "optimal" and r["transfers"]["feasible_margin"]
    assert r["linearization_gap"] <= 1e-6          # w_hu = T_h if x_hu = 1, else 0
    assert r["objective"] == pytest.approx(r["transfers"]["revenue"], rel=1e-9)
    F = np.ones((1, m.G))                           # Monte Carlo with factor 1 = nominal evaluation
    assert montecarlo.simulate(m, r["x"], 3, F, transfers=True)["expected_revenue"] == pytest.approx(
        r["transfers"]["revenue"], rel=1e-12)
    with pytest.raises(ValueError):
        exact.solve(m, 3, 0.06, lam=0.5, transfers=True)


def test_without_transfers_nothing_changes():
    """Data regenerated with transfers to non-optimised categories: the original model gives the committed results."""
    products, summary = generate_synthetic.generate(2026)
    pd.testing.assert_frame_equal(products, pd.read_csv(os.path.join(DATA, "scenario_products.csv")))
    pd.testing.assert_frame_equal(summary, pd.read_csv(os.path.join(DATA, "scenario_summary.csv")))
    ref = json.load(open(os.path.join(ROOT, "benchmarks", "python_reference.json")))
    m = model.load(DATA)
    for name, z in {"R": m.R, "A": m.A, "V": m.V, "M": m.M, "L": m.L}.items():
        assert sum(map(sum, z)) == ref["checksums"][name], name
    for row in ref["exact"]:
        r = exact.solve(m, row["target"], row["margin"])
        assert r["status"] == row["status"]
        if r["status"] == "optimal":
            assert r["x"] == row["x"] and r["revenue"] == pytest.approx(row["revenue"], rel=1e-12)
