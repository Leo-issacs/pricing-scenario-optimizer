"""Cross-check: the Rust core must reproduce the Python reference (model coefficients and exact optima)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))
from pricing_ref import exact, model  # noqa: E402

DATA = os.path.join(ROOT, "data", "synthetic")
BIN = os.path.join(ROOT, "rust", "target", "release", "pricing_opt")


def rust_report(targets):
    out = subprocess.run([BIN, "--data", DATA, "report", "--targets", targets, "--seeds", "0"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_model_and_exact_optima_match():
    m = model.load(DATA)
    rs = rust_report("0,3,6,7")
    assert [list(g) for g in m.groups] == rs["groups"]
    assert m.x0 == rs["x0"] and m.priority == rs["priority"]
    for name, z in {"R": m.R, "A": m.A, "V": m.V, "M": m.M, "L": m.L}.items():
        py = sum(map(sum, z))
        assert abs(py - rs["checksums"][name]) <= 1e-9 * abs(py)
    for row in rs["exact"]:
        py = exact.solve(m, row["target"], row["margin"])
        r = row["result"]
        assert py["status"] == r["status"]
        if py["status"] == "optimal":
            assert abs(py["revenue"] - r["revenue"]) <= 1e-7 * py["revenue"]
    # With transfers several portfolios reach the same optimum (6 of the 14 feasible targets in the benchmark run
    # pick different vectors), so compare revenue and feasibility, not the vector.
    for row in rs["exact_transfers"]:
        py = exact.solve(m, row["target"], row["margin"], transfers=True)
        r = row["result"]
        assert py["status"] == r["status"]
        if py["status"] == "optimal":
            pt, rt = py["transfers"], r["transfers"]
            assert abs(pt["revenue"] - rt["revenue"]) <= 1e-7 * pt["revenue"]
            assert pt["feasible"] and rt["feasible"] and pt["feasible_margin"] and rt["feasible_margin"]
            assert r["linearization_gap"] <= 1e-6


def test_cli_rejects_lambda_with_transfers():
    p = subprocess.run([BIN, "--data", DATA, "exact", "--target", "3", "--lambda", "0.5", "--transfers"],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "cannot be used with" in p.stderr
