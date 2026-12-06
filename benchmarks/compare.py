"""Build benchmarks/RESULTS.md from the Python reference and the Rust report.

    python python/run_reference.py --out benchmarks/python_reference.json
    ./rust/target/release/pricing_opt report > benchmarks/rust_report.json
    python benchmarks/compare.py
"""
import json
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
py = json.load(open(os.path.join(HERE, "python_reference.json")))
rs = json.load(open(os.path.join(HERE, "rust_report.json")))

lines = [f"# Python vs Rust (synthetic dataset, {len(py['groups'])} groups, {sum(py['n_scen']):,} binary variables)", ""]
env = os.path.join(HERE, "ENVIRONMENT.md")   # written by .github/workflows/benchmarks.yml: where the times were measured
if os.path.exists(env):
    lines += [open(env, encoding="utf-8-sig").read().strip(), ""]
lines += ["## Exact MILP (HiGHS)", "",
         "| Target WPI | Margin | Status | Revenue (Python) | Revenue (Rust) | Same optimum | Time Python (s) | Time Rust (s) |",
         "|---|---|---|---|---|---|---|---|"]
for a, b in zip(py["exact"], rs["exact"]):
    r = b["result"]
    same = a["status"] == r["status"] and abs(a.get("revenue", 0) - r.get("revenue", 0)) <= 1e-7 * max(1, a.get("revenue", 1))
    rev = lambda z: f"{z['revenue'] / 1e6:,.3f} M" if "revenue" in z else "—"
    lines.append(f"| {a['target']:.0f}% | {a['margin']} | {a['status']} | {rev(a)} | {rev(r)} | {'yes' if same else 'NO'} | {a['time']:.2f} | {r['time']:.2f} |")
lines += ["", "Both call the same solver (HiGHS), so MILP times are similar; what matters is that the optima are identical."]
if "exact_transfers" in py and "exact_transfers" in rs:
    lines += ["", "## Exact MILP with volume transfers", "",
              f"{sum(py['n_scen']):,} binaries + {sum(py['n_scen']):,} + {len(py['groups'])} continuous variables "
              "(McCormick linearisation of the transfer value). Revenue includes the transfers.", "",
              "| Target WPI | Margin | Status | Revenue (Python) | Revenue (Rust) | Same optimum | Time Python (s) | Time Rust (s) |",
              "|---|---|---|---|---|---|---|---|"]
    for a, b in zip(py["exact_transfers"], rs["exact_transfers"]):
        r = b["result"]
        rev = lambda z: z["transfers"]["revenue"] if "transfers" in z else None
        same = a["status"] == r["status"] and (rev(a) is None or abs(rev(a) - rev(r)) <= 1e-7 * rev(a))
        fmt = lambda v: "—" if v is None else f"{v / 1e6:,.3f} M"
        lines.append(f"| {a['target']:.0f}% | {a['margin']} | {a['status']} | {fmt(rev(a))} | {fmt(rev(r))} | "
                     f"{'yes' if same else 'NO'} | {a['time']:.2f} | {r['time']:.2f} |")
lines += ["", "## Memetic algorithm (40 individuals, 100 generations, 3 seeds per target)", "",
          "| Target WPI | Mean gap Python (%) | Mean gap Rust (%) | Mean time Python (s) | Mean time Rust (s) | Speed-up | All feasible |",
          "|---|---|---|---|---|---|---|"]
opt = {e["target"]: e.get("revenue") for e in py["exact"] if e["margin"] == 0}
speedups = []
for w in sorted({x["target"] for x in py["memetic"]}):
    p = [x for x in py["memetic"] if x["target"] == w]
    r = [x for x in rs["memetic"] if x["target"] == w]
    gp = st.mean(100 * (opt[w] - x["revenue"]) / opt[w] for x in p)
    gr = st.mean(100 * (opt[w] - x["solution"]["revenue"]) / opt[w] for x in r)
    tp, tr = st.mean(x["time"] for x in p), st.mean(x["time"] for x in r)
    speedups.append(tp / tr)
    feas = all(x["feasible"] for x in p) and all(x["solution"]["feasible"] for x in r)
    lines.append(f"| {w:.0f}% | {abs(gp):.4f} | {abs(gr):.4f} | {tp:.2f} | {tr:.3f} | {tp / tr:.0f}x | {'yes' if feas else 'no'} |")
lines += ["", f"Median speed-up of the memetic algorithm (model without transfers): **{st.median(speedups):.0f}x**. "
          "Runs are not bit-identical because the random number generators differ (Mersenne Twister vs ChaCha8); "
          "quality is compared through the gap to the exact optimum.", "",
          "## Monte Carlo (1,000 replicas, solution with margin)", "",
          "| Target WPI | E[revenue] Python | E[revenue] Rust | P(in window) Python | P(in window) Rust |", "|---|---|---|---|---|"]
for a, b in zip(py["montecarlo"], rs["montecarlo"]):
    rb = b["robustness"]
    lines.append(f"| {a['target']:.0f}% | {a['expected_revenue'] / 1e6:,.3f} M | {rb['expected_revenue'] / 1e6:,.3f} M | "
                 f"{100 * a['p_window']:.1f}% | {100 * rb['p_window']:.1f}% |")
se = lambda ci: (ci[1] - ci[0]) / 2 / 1.96   # standard error of the mean, from the 95% interval
z = max(abs(b["robustness"]["expected_revenue"] - a["expected_revenue"]) / math.hypot(se(a["ci95"]), se(b["robustness"]["ci95"]))
        for a, b in zip(py["montecarlo"], rs["montecarlo"]))
lines += ["", "Different random number streams, same distribution. Each implementation reuses one set of 1,000 draws for "
          f"every target, so the gap between them is about the same for all targets. Largest gap: {z:.2f} standard errors "
          f"of the difference, {'below' if z < 1.96 else 'above'} the 1.96 that would make it significant at 95%."]
open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
