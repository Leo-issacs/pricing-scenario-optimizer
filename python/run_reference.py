"""Run the Python reference and write a JSON report used to cross-check the Rust implementation.

    python python/run_reference.py --data data/synthetic --out benchmarks/python_reference.json
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pricing_ref import exact, memetic, model, montecarlo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default="benchmarks/python_reference.json")
    ap.add_argument("--targets", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--generations", type=int, default=100)
    a = ap.parse_args()
    t0 = time.perf_counter()
    m = model.load(a.data)
    t_load = time.perf_counter() - t0
    report = {"load_time": t_load, "groups": [list(g) for g in m.groups], "n_scen": m.n_scen, "x0": m.x0,
              "priority": m.priority,
              "checksums": {"R": sum(map(sum, m.R)), "A": sum(map(sum, m.A)), "V": sum(map(sum, m.V)),
                            "M": sum(map(sum, m.M)), "L": sum(map(sum, m.L))},
              "exact": [], "memetic": [], "montecarlo": [], "exact_transfers": []}
    F = montecarlo.demand_factors(m, 1000, 7)
    for w in [float(v) for v in a.targets.split(",")]:
        for d in (0.0, 0.06):
            r = exact.solve(m, w, d)
            report["exact"].append({"target": w, "margin": d, **r})
            if r["status"] == "optimal" and d == 0.06:
                report["montecarlo"].append({"target": w, **montecarlo.simulate(m, r["x"], w, F)})
            report["exact_transfers"].append({"target": w, "margin": d, **exact.solve(m, w, d, transfers=True)})
        if w <= 5:
            for seed in range(a.seeds):
                t1 = time.perf_counter()
                x, _, evals = memetic.run(m, w, seed, True, a.generations)
                sol = model.describe(m, x, w)
                report["memetic"].append({"target": w, "seed": seed, "time": time.perf_counter() - t1,
                                          "evaluations": evals, **sol})
            print("target", w, "done", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
