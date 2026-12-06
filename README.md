# Pricing Scenario Optimizer

Choose one price scenario per region-category group so that total revenue is maximised while the
portfolio's **Weighted Price Increase (WPI)** stays inside a target window — exactly, in about one second,
with a memetic algorithm as a fallback and a Monte Carlo check of how robust the answer is.

Built from a university challenge with a beverage bottler (industry partner of the course
*Stochastic Optimization*, Tecnológico de Monterrey). **The partner's data is confidential and is not in
this repository**: everything here runs on a synthetic dataset with invented values and group layout.

This repository was published as a single commit, from a private development history, to keep the partner's data
confidential.

The core was first written in Python for the course and then **ported to Rust**; the Python version is kept
as a reference implementation and the two are cross-checked automatically.

> 🇲🇽 Resumen en español al final.

## The problem

| | |
|---|---|
| Decision | one scenario per group (22 groups, 34–865 scenarios each, ~10⁵⁰ combinations) |
| Objective | maximise revenue (optionally minus a cannibalisation cost) |
| Constraint | `w ≤ WPI(x) ≤ w + 1`, with `WPI(x) = 100 · Σ Δpᵢ·Rᵢ / Σ Rᵢ` (revenue-weighted price change) |
| Constraint | priority groups may not lose more than 0.5 points of value share |

## Key idea: the ratio constraint is linear

WPI is a ratio of two sums, which looks non-linear. But total revenue is always positive, so

```
w ≤ 100·A(x)/R(x) ≤ w + 1   ⟺   Σ (100·a_gs − w·r_gs)·x_gs ≥ 0   and   Σ (100·a_gs − (w+1)·r_gs)·x_gs ≤ 0
```

With "one scenario per group" the whole problem becomes a **multiple-choice knapsack MILP** that HiGHS solves
to proven optimality — or proves infeasible — in about a second. The partner's original approach was a genetic
algorithm with a binary penalty, which cannot tell "infeasible target" from "the search was not long enough".

## Volume transfers as decision-dependent variables

When a price changes, part of the volume moves to (or away from) the other categories of the region. The course
version handled this as an optional cannibalisation cost `λ·L(x)`, with `λ = 0` in the recommendation. The
industry partner's feedback was that it should not be a weight to tune: the transfer is an effect of the chosen
prices, so it belongs in the volume, revenue and WPI that the solution produces. `--transfers` models it that way:

| | |
|---|---|
| Volume received by group h | `T_h = Σ_g Σ_s τ_gs,h · x_gs` (other groups of the same region): a variable |
| Its value | `p_hu · T_h · x_hu`, at the price of the scenario chosen in h (`p_hu = r_hu / v_hu`) |
| Linearisation | `w_hu = T_h · x_hu` with McCormick's four inequalities on `L_h ≤ T_h ≤ U_h`, plus `Σ_u w_hu = T_h` |
| Categories not optimised in the region | valued at their mean base price where they are optimised |
| WPI and value share | include the transfers; value share of priority groups becomes a linear row |

Because `x` is binary, the McCormick envelope is exact, not a relaxation: at any integer point it forces
`w_hu = T_h` when `x_hu = 1` and `0` otherwise. The tests check `w = T·x` at the solution and compare the optimum
with full enumeration of small instances. Formulation and limitations: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).
`--lambda` remains only as the legacy option, and the CLI rejects it together with `--transfers`.

## Results (synthetic data)

| | |
|---|---|
| Exact MILP | proven optimum for every target 0–6% (maximum attainable WPI 6.28%), infeasibility proven at 7%, < 3 s each |
| Memetic vs exact | mean gap ≤ 0.01% in both versions, 100% feasible runs |
| **Rust vs Python** | **identical optima** in all 16 MILP runs; memetic **~168x faster** (model without transfers; 0.13 s vs 22 s per run, same GitHub runner; 195x in an earlier run on a different runner type: the speed-up depends on the runner) |
| Exact MILP with transfers | proven optimum for every target 0–6%, 7% infeasible; Python and Rust reach the same optimal revenue in all 16 runs (Python 2–12 s, Rust 14–21 s per run, same GitHub runner; Rust's HiGHS 1.16 presolve is slower on this model, see [MIGRATION](docs/MIGRATION.md)); 5,747 binaries + 5,769 continuous, 23,062 rows; changes 4–12 of the 22 groups |
| Robustness | a 0.06 pp safety margin inside the window keeps the WPI target under demand noise in 99.8–100% of 1,000 replicas |

Full tables: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md). Method: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).
Why and how the port was done: [`docs/MIGRATION.md`](docs/MIGRATION.md).

## Repository layout

```
data/synthetic/        synthetic dataset (invented values, see data/README.md)
python/                generate_synthetic.py, pricing_ref/ (reference implementation), tests/
rust/                  pricing_opt crate: data, model, exact (HiGHS), memetic, montecarlo + CLI
benchmarks/            Python vs Rust reports and RESULTS.md
docs/                  methodology and migration notes
```

## Quick start

Requirements: Rust (stable), CMake and a C++ compiler (to build HiGHS), Python 3.11+.

```bash
# Rust core
cd rust && cargo build --release && cd ..
./rust/target/release/pricing_opt exact --target 3 --margin 0.06
./rust/target/release/pricing_opt exact --target 3 --margin 0.06 --transfers   # volume transfers as variables
./rust/target/release/pricing_opt memetic --target 3 --seed 0
./rust/target/release/pricing_opt memetic --target 5 --baseline      # partner's baseline GA
./rust/target/release/pricing_opt robustness --target 3
./rust/target/release/pricing_opt robustness --target 3 --transfers

# Python reference and cross-check
pip install -r requirements.txt
python python/generate_synthetic.py --seed 2026      # regenerates data/synthetic
pytest python/tests
cd rust && cargo test --release
```

## Credits

Team project (Equipo 6): **Leonardo Orozco** (technical lead: problem formulation, exact model, integration,
Rust port), Lucero Díaz, Rafael Fúnez and Gabriel Morell. Course: Stochastic Optimization (MA2004B),
Tecnológico de Monterrey.

## License

MIT

---

## Resumen en español

Herramienta para elegir un escenario de precio por grupo región–categoría que maximiza el ingreso con el
**WPI** dentro de una ventana objetivo. La idea central es que la restricción del WPI, aunque es un cociente,
se vuelve lineal porque el ingreso total siempre es positivo. Eso permite resolver el problema de forma exacta
con programación entera (HiGHS) en alrededor de un segundo y demostrar cuándo una meta es infactible.

El proyecto nació de un reto académico con una embotelladora. Los datos del socio son confidenciales, así que
el repositorio usa datos sintéticos inventados y se publicó como un solo commit, a partir de un historial privado.
El núcleo se escribió primero en Python y
después se migró a Rust: ambos dan exactamente los mismos óptimos y el algoritmo memético es unas 168 veces más
rápido en Rust (modelo sin transferencias; 195 veces en otra corrida con otro tipo de runner: el speed-up
depende del runner).

Por retroalimentación del socio, las transferencias de volumen entre categorías ya no son un peso opcional sino
un efecto de la solución: con `--transfers` el volumen que recibe cada grupo es una variable y su valor se
linealiza de forma exacta (McCormick), así que el modelo sigue dando óptimos demostrados.
