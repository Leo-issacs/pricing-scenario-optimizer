# From Python to Rust

## Why

The course version was a Python notebook. It was correct, but the memetic algorithm took ~15 s per run, and
the experimental design needs hundreds of runs (targets × seeds × instances). The goal of the port was a
fast, typed, testable core that can be scaled later, without losing confidence in the results.

## What was ported

| Python (reference) | Rust | Notes |
|---|---|---|
| `pricing_ref/model.py` | `src/data.rs`, `src/model.rs` | CSV aggregation, competition matrix, cannibalisation cost, priority groups |
| `pricing_ref/exact.py` (SciPy `milp`) | `src/exact.rs` (`highs` crate) | Same solver (HiGHS), same linearised rows |
| `pricing_ref/memetic.py` | `src/memetic.rs` | Same operators and parameters |
| `pricing_ref/montecarlo.py` | `src/montecarlo.rs` | Same factor model |

Design changes in Rust:

* The value-share shortfall of every scenario is precomputed once instead of being recomputed inside the search loops.
* Neighbour moves update running totals incrementally (O(1) per candidate move).
* Seeded `ChaCha8Rng` makes every run reproducible across platforms.

## How correctness was checked

1. **Model coefficients:** the five checksums (Σr, Σa, Σv, Σm, Σl), group order, base scenarios and priority
   groups match the Python reference to relative error < 10⁻¹⁴.
2. **Exact optima:** identical objective value in all 16 runs (targets 0–7%, with and without margin),
   including the two infeasible targets. Where several optimal portfolios exist, the solver may pick a
   different but equally good one. With volume transfers this happens in 6 of the 14 feasible targets, so the
   cross-check compares revenue and feasibility, not the vector.
3. **Brute force:** `tests/linearization.rs` enumerates every portfolio of 120 random small instances and
   checks that the MILP returns the true optimum (or infeasibility).
4. **Metaheuristic:** the random number generators differ, so runs are compared through quality (gap to
   the exact optimum) and feasibility, not bit by bit.

`python/tests/test_crosscheck.py` runs checks 1–2 in CI.

## Result

The memetic algorithm is ~168x faster in Rust with the same quality (model without transfers; both measured on the
same GitHub runner). An earlier run on a different runner type gave 195x: the speed-up depends on the runner, so
only figures from the same run are compared. The MILP time without transfers is the same in both versions because
both call HiGHS. See `benchmarks/RESULTS.md`.

The model with volume transfers (`--transfers`) exists in both versions and is cross-checked the same way: same
optimal revenue in all 16 runs. Its MILP is slower in Rust (14–21 s vs 2–12 s per run on the same runner).

### Why the MILP with transfers is slower in Rust: the HiGHS version

The two versions do not run the same HiGHS: the `highs` crate (highs-sys 1.16.0) bundles **HiGHS 1.16.0**, and
SciPy 1.18.1 bundles **HiGHS 1.12.0**. Everything else HiGHS receives is the same:

| | Python (SciPy) | Rust (`highs` crate) |
|---|---|---|
| Rows, columns | 23,062, 11,516 | 23,062, 11,516 |
| Non-zeros | 102,864 | 115,445 passed, of which 12,581 explicit zeros; HiGHS keeps the same 102,864 |
| Row order | McCormick rows, then all `Σ_u w_hu = T_h` | McCormick and `Σ_u w_hu = T_h` interleaved by group |
| Bounds | x [0, 1]; w, T [L_h, 0] (L_h from −626 to −22) | same |
| `Σ_u w_hu = T_h` | 22 rows | 22 rows |
| Options | mip_rel_gap 1e-9, time_limit 60, presolve on, default threads | mip_rel_gap 1e-9, time_limit 60, default presolve and threads |
| Objective sense | minimise −R′ | maximise R′ |

To separate the version from the way the model is assembled, both assemblies were solved with both versions
(highspy 1.12.0 and 1.16.0, targets 3% and 7% with δ = 0.06, the same laptop for all runs):

| HiGHS | Assembly | 3% (s) | 7%, infeasible (s) | Presolve (s) | Nodes | LP iterations (3%) |
|---|---|---|---|---|---|---|
| 1.12.0 | Python | 3.9 | 3.7 | ≈ 1 | 0 / 1 | 444 |
| 1.12.0 | Rust | 3.9 | 3.7 | ≈ 1 | 0 / 1 | 444 |
| 1.16.0 | Python | 14.6 | 14.4 | 12.5 | 0 / 1 | 444 |
| 1.16.0 | Rust | 14.5 | 14.4 | 12.5 | 0 / 1 | 444 |

The assembly makes no difference. With 1.16.0, presolve makes exactly the same reductions (to 16,892 rows,
11,234 columns, 94,330 non-zeros), and branch and bound explores the same nodes with the same LP iterations,
but presolve takes about 12.5 s instead of about 1 s. Almost all of that time goes into the step from 17,315 to
16,892 rows. The ~14 s Rust takes on the GitHub runner matches the 1.16.0 runs. The HiGHS version is kept as is;
the model without transfers is not affected.

## Next steps

* Rust bindings for Python (PyO3) so notebooks and the dashboard can call the Rust core directly.
* Parallel seeds with Rayon.
* Volume transfers in the memetic algorithm (today only the exact model has them).
* Re-check the MILP with transfers on later HiGHS releases (slower presolve in 1.16.0, see above).
* Larger synthetic instances to find where the exact model stops being practical.
