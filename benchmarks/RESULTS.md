# Python vs Rust (synthetic dataset, 22 groups, 5,747 binary variables)

Measured on a GitHub Actions runner on 2026-12-06 01:12 UTC, targets 0,1,2,3,4,5,6,7, 3 seeds, 100 generations.

| Runner | |
|---|---|
| CPU | INTEL(R) XEON(R) PLATINUM 8573C |
| Cores | 2 |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-1020-azure |
| Rust | rustc 1.100.1 (20ddd0171 2026-11-25) |
| Python | Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 |

## Exact MILP (HiGHS)

| Target WPI | Margin | Status | Revenue (Python) | Revenue (Rust) | Same optimum | Time Python (s) | Time Rust (s) |
|---|---|---|---|---|---|---|---|
| 0% | 0.0 | optimal | 254.634 M | 254.634 M | yes | 0.05 | 0.04 |
| 0% | 0.06 | optimal | 254.584 M | 254.584 M | yes | 0.45 | 0.40 |
| 1% | 0.0 | optimal | 255.205 M | 255.205 M | yes | 0.93 | 0.83 |
| 1% | 0.06 | optimal | 255.183 M | 255.183 M | yes | 0.85 | 0.72 |
| 2% | 0.0 | optimal | 255.431 M | 255.431 M | yes | 0.78 | 0.64 |
| 2% | 0.06 | optimal | 255.431 M | 255.431 M | yes | 0.83 | 0.67 |
| 3% | 0.0 | optimal | 255.426 M | 255.426 M | yes | 0.97 | 0.82 |
| 3% | 0.06 | optimal | 255.426 M | 255.426 M | yes | 0.80 | 0.67 |
| 4% | 0.0 | optimal | 255.155 M | 255.155 M | yes | 0.91 | 0.78 |
| 4% | 0.06 | optimal | 255.113 M | 255.113 M | yes | 0.89 | 0.71 |
| 5% | 0.0 | optimal | 254.039 M | 254.039 M | yes | 0.83 | 0.74 |
| 5% | 0.06 | optimal | 253.944 M | 253.944 M | yes | 1.59 | 0.88 |
| 6% | 0.0 | optimal | 252.042 M | 252.042 M | yes | 0.88 | 0.73 |
| 6% | 0.06 | optimal | 251.893 M | 251.893 M | yes | 0.79 | 0.66 |
| 7% | 0.0 | infeasible | — | — | yes | 0.14 | 0.15 |
| 7% | 0.06 | infeasible | — | — | yes | 0.10 | 0.10 |

Both call the same solver (HiGHS), so MILP times are similar; what matters is that the optima are identical.

## Exact MILP with volume transfers

5,747 binaries + 5,747 + 22 continuous variables (McCormick linearisation of the transfer value). Revenue includes the transfers.

| Target WPI | Margin | Status | Revenue (Python) | Revenue (Rust) | Same optimum | Time Python (s) | Time Rust (s) |
|---|---|---|---|---|---|---|---|
| 0% | 0.0 | optimal | 254.530 M | 254.530 M | yes | 5.39 | 15.14 |
| 0% | 0.06 | optimal | 254.488 M | 254.488 M | yes | 2.55 | 14.26 |
| 1% | 0.0 | optimal | 255.007 M | 255.007 M | yes | 2.32 | 14.03 |
| 1% | 0.06 | optimal | 254.985 M | 254.985 M | yes | 3.36 | 15.54 |
| 2% | 0.0 | optimal | 255.083 M | 255.083 M | yes | 2.46 | 13.92 |
| 2% | 0.06 | optimal | 255.083 M | 255.083 M | yes | 2.48 | 13.95 |
| 3% | 0.0 | optimal | 255.071 M | 255.071 M | yes | 2.49 | 14.18 |
| 3% | 0.06 | optimal | 255.069 M | 255.069 M | yes | 2.44 | 13.95 |
| 4% | 0.0 | optimal | 254.638 M | 254.638 M | yes | 3.05 | 14.71 |
| 4% | 0.06 | optimal | 254.584 M | 254.584 M | yes | 12.44 | 21.09 |
| 5% | 0.0 | optimal | 252.990 M | 252.990 M | yes | 6.18 | 18.03 |
| 5% | 0.06 | optimal | 252.869 M | 252.869 M | yes | 2.80 | 14.31 |
| 6% | 0.0 | optimal | 250.261 M | 250.261 M | yes | 5.52 | 17.17 |
| 6% | 0.06 | optimal | 250.023 M | 250.023 M | yes | 3.35 | 14.99 |
| 7% | 0.0 | infeasible | — | — | yes | 2.20 | 13.74 |
| 7% | 0.06 | infeasible | — | — | yes | 2.23 | 13.72 |

## Memetic algorithm (40 individuals, 100 generations, 3 seeds per target)

| Target WPI | Mean gap Python (%) | Mean gap Rust (%) | Mean time Python (s) | Mean time Rust (s) | Speed-up | All feasible |
|---|---|---|---|---|---|---|
| 0% | 0.0052 | 0.0006 | 24.75 | 0.157 | 158x | yes |
| 1% | 0.0000 | 0.0009 | 20.48 | 0.152 | 135x | yes |
| 2% | 0.0000 | 0.0000 | 14.82 | 0.090 | 164x | yes |
| 3% | 0.0001 | 0.0001 | 17.38 | 0.101 | 172x | yes |
| 4% | 0.0040 | 0.0067 | 25.12 | 0.140 | 179x | yes |
| 5% | 0.0000 | 0.0000 | 27.81 | 0.128 | 218x | yes |

Median speed-up of the memetic algorithm (model without transfers): **168x**. Runs are not bit-identical because the random number generators differ (Mersenne Twister vs ChaCha8); quality is compared through the gap to the exact optimum.

## Monte Carlo (1,000 replicas, solution with margin)

| Target WPI | E[revenue] Python | E[revenue] Rust | P(in window) Python | P(in window) Rust |
|---|---|---|---|---|
| 0% | 254.252 M | 254.712 M | 99.9% | 100.0% |
| 1% | 254.851 M | 255.312 M | 99.9% | 100.0% |
| 2% | 255.098 M | 255.560 M | 100.0% | 100.0% |
| 3% | 255.093 M | 255.555 M | 100.0% | 100.0% |
| 4% | 254.780 M | 255.241 M | 100.0% | 99.8% |
| 5% | 253.613 M | 254.073 M | 100.0% | 100.0% |
| 6% | 251.563 M | 252.021 M | 100.0% | 100.0% |

Different random number streams, same distribution. Each implementation reuses one set of 1,000 draws for every target, so the gap between them is about the same for all targets. Largest gap: 1.58 standard errors of the difference, below the 1.96 that would make it significant at 95%.
