# Methodology

## Data model

Each product row gives, for one scenario of one region-category group, the base and simulated price and
volume, plus the group's value share. Rows are aggregated per scenario:

| Symbol | Meaning |
|---|---|
| `r_gs` | revenue of scenario `s` in group `g`: Σ simulated price × optimised volume |
| `a_gs` | Σ (simulated / base price − 1) × revenue — numerator of the WPI |
| `v_gs`, `m_gs` | volume and implied market size (revenue / value share) |
| `σ_gs` | value share of the group in that scenario |
| `l_gs` | legacy cannibalisation cost: volume transferred away from sibling categories, valued at their base unit price and weighted by the competition level ρ |
| `τ_gs,c` | volume transfer (VTM) from scenario `s` of group `g` to category `c` of the same region (negative = `c` loses volume) |

Every group has exactly one no-change scenario (`x0`), which is the current price list.

## Exact model

```
max   Σ_g Σ_s (r_gs − λ·l_gs) · x_gs
s.t.  Σ_s x_gs = 1                                  for every group g
      Σ_g Σ_s (100·a_gs − (w + δ)·r_gs) · x_gs ≥ 0
      Σ_g Σ_s (100·a_gs − (w + 1 − δ)·r_gs) · x_gs ≤ 0
      x_gs = 0   if g is a priority group and σ_gs < σ⁰_g − ε
      x_gs ∈ {0, 1}
```

* The two WPI rows are the ratio window `w + δ ≤ WPI ≤ w + 1 − δ` multiplied by total revenue, which is positive.
* `δ` is a safety margin inside the window (0.06 pp) that protects the target when demand deviates from the forecast.
* Priority groups are those whose external competition weight `(1 − σ⁰_g)·R⁰_g / ΣR⁰` is in the top quartile.

This is a multiple-choice knapsack; HiGHS solves the full instance (≈5,700 binaries) in under three seconds,
and certifies infeasibility for targets above the maximum attainable WPI.

## Exact model with volume transfers (`--transfers`)

The cannibalisation cost above is a weight (λ) on a fixed estimate. The industry partner's feedback was that
volume transfers are not optional: they are an effect of the chosen prices on the volume of the other categories,
and their size depends on the decision. In this model they are variables.

Notation: for an optimised group `h` and its scenario `u`, `p_hu = r_hu / v_hu` (unit price) and
`α_hu = a_hu / v_hu` (price-change numerator per unit). A category `c` that exists in the data but is not
optimised in the region is valued at its mean base price where it is optimised, `p̄_c = Σ R⁰ / Σ V⁰`, and
`e_gs = Σ_c p̄_c · τ_gs,c` is the value scenario `s` of `g` sends there.

Variables: `x_gs ∈ {0, 1}`; `T_h`, the volume group `h` receives from the other groups of its region;
`w_hu = T_h · x_hu`, the received volume if scenario `u` is chosen in `h` (0 otherwise).

```
R'(x, w) = Σ_g Σ_s (r_gs + e_gs) · x_gs + Σ_h Σ_u p_hu · w_hu          revenue including transfers
A'(x, w) = Σ_g Σ_s a_gs · x_gs        + Σ_h Σ_u α_hu · w_hu          WPI numerator

max   R'(x, w)
s.t.  Σ_s x_gs = 1                                                    for every group g
      T_h = Σ_g≠h, same region Σ_s τ_gs,h · x_gs                      for every group h
      w_hu ≤ U_h · x_hu                    w_hu ≥ L_h · x_hu           McCormick
      w_hu ≤ T_h − L_h · (1 − x_hu)        w_hu ≥ T_h − U_h · (1 − x_hu)
      Σ_u w_hu = T_h                                                  valid equality
      100·A' − lo·R' ≥ 0      100·A' − hi·R' ≤ 0                      lo = target + δ, hi = target + 1 − δ
      Σ_u (r_gu − k_g·m_gu) · x_gu + (1 − k_g) · Σ_u p_gu · w_gu ≥ 0   priority g, k_g = σ⁰_g − ε
      L_h ≤ T_h ≤ U_h,   L_h = Σ_g min_s τ_gs,h,   U_h = Σ_g max_s τ_gs,h
```

* **The linearisation is exact.** With `x_hu = 0` the first two inequalities give `w_hu = 0`; with `x_hu = 1` the
  last two give `w_hu = T_h`. It is a reformulation of the bilinear term, not a relaxation, so the optimum is the
  true optimum. `Σ_u w_hu = T_h` is implied at integer points but tightens the LP relaxation; on the partner's
  data HiGHS did not close the gap in 300 s without it.
* **Value share.** With the received volume, the group sells `r + p·T` in a market `m + p·T` (competitors'
  sales do not move), so `(r + p·T) / (m + p·T) ≥ k` is the linear row above. It replaces the scenario filter
  of the model without transfers, which is the special case `T = 0`.
* **Size:** N binaries, N + G continuous variables, 3G + 4N + |priority| + 2 rows. Synthetic instance: 5,747
  binaries, 5,769 continuous variables, 23,062 rows; HiGHS proves the optimum for every target 0–6% (7% is
  infeasible) in 2–12 s with SciPy and 14–21 s with the Rust crate, on the same GitHub runner
  (`benchmarks/RESULTS.md`); the difference is the HiGHS version's presolve (`docs/MIGRATION.md`).
* **Effect on the synthetic data:** re-optimising with transfers changes 4–12 of the 22 groups and gains
  0.03–0.36 M over the previous optimum evaluated with transfers. That previous optimum leaves the 0.06 pp
  safety margin at targets 0–1% and breaks the value share of a priority group at 5–6%.

## Memetic algorithm

* Population 40, 100 generations, binary tournament, uniform crossover (0.9), per-group mutation 1/G, elitism of 2.
* **Repair:** greedy single-group moves that reduce the violation the most.
* **Local search** (probability 0.2): best-improvement single-group moves that keep feasibility.
* **Deb's rules:** feasible beats infeasible; between infeasible, smaller violation wins.

The partner's baseline uses the same GA without repair or local search and gives every infeasible
solution the same fitness (binary penalty), so it has no gradient towards feasibility; it is run with
50,000 generations to spend a similar amount of time.

## Monte Carlo robustness

Each replica multiplies the revenue of every group by a lognormal factor with mean 1: a regional factor
(σ = 5%) times a group factor (σ = 3%). Reported: expected revenue with a 95% confidence interval and the
probability that the realised WPI stays inside the window. The standard deviations are assumptions,
because the original data has no forecast errors.

With transfers, each transfer is multiplied by the demand factor of the group that sends it, and prices stay at
the chosen scenarios. The factors have mean 1 and do not depend on the decision, and revenue is linear in them,
so the expected revenue equals the nominal revenue up to sampling noise. The simulation is useful for the
probability of staying inside the window, not for re-ranking portfolios by expected revenue.

## Limitations

* Demand uncertainty is hypothetical (no forecast errors available).
* The cannibalisation cost `λ·l_gs` is kept only as a legacy option (λ = 0 by default); `--transfers` replaces it.
* With transfers, the sign convention of the VTM (negative = the destination category loses volume) and the
  price of categories that are not optimised in a region (their mean base price where they are optimised) are
  assumptions that need to be confirmed with the data owner.
* The safety margin δ = 0.06 pp was calibrated without transfers; with transfers it has to be recalibrated with
  the Monte Carlo that includes them.
* The memetic algorithm, and therefore the Rust vs Python speed-up, use the model without transfers.
* The synthetic dataset is invented (values and group layout): results illustrate the method, not the partner's figures.
