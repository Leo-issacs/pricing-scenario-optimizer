"""Generate a synthetic pricing-scenario dataset.

The challenge data belongs to the industry partner and is not published. Values and group layout
here are invented: regions x categories groups, a variable number of price scenarios per group,
exactly one no-change scenario per group, product-level prices and volumes, group-level value
share, and volume transfers (VTM) towards the other categories of the region: optimised ones (siblings)
and ones that are not optimised there. When the price rises the transfer is almost always negative
(the destination category loses volume); in total it is about 5-15% of the volume the group loses.

Usage:
    python python/generate_synthetic.py --seed 2026 --out data/synthetic
"""
import argparse
import os

import numpy as np
import pandas as pd

REGIONS_SMALL = ["R01", "R02", "R03", "R04"]
REGION_BIG = "R05"
CATS_SMALL = ["C01", "C02", "C03", "C04"]
CATS_BIG = ["C05", "C06", "C07", "C08", "C09", "C10"]
ALL_CATS = CATS_SMALL + CATS_BIG
PMAX = 0.10      # max price increase per product in a scenario
ELO, EHI = -2.0, -0.5   # range of own-price elasticities


def groups():
    out = [(r, c) for r in REGIONS_SMALL for c in CATS_SMALL]
    out += [(REGION_BIG, c) for c in CATS_BIG]
    return out


def generate(seed: int):
    rng = np.random.default_rng(seed)
    # second stream for transfers to non-optimised categories: every value drawn from rng stays as before
    rng_ext = np.random.default_rng([seed, 1])
    gs = groups()
    cat_price = {c: rng.uniform(60, 350) for c in ALL_CATS}
    product_rows, summary_rows = [], []
    pid = 0
    for region, cat in gs:
        n_scen = int(np.clip(rng.lognormal(np.log(220), 0.9), 4, 865))
        n_prod = int(rng.integers(2, 13))
        base_price = cat_price[cat] * rng.lognormal(0, 0.15, n_prod)
        base_vol = rng.lognormal(np.log(6000), 1.0, n_prod)
        elasticity = rng.uniform(ELO, EHI, n_prod)
        sigma0 = rng.uniform(0.35, 0.85)
        market0 = (base_price * base_vol).sum() / sigma0
        base_idx = int(rng.integers(0, n_scen))
        region_cats = CATS_SMALL if region != REGION_BIG else CATS_BIG
        siblings = [c for c in region_cats if c != cat]
        beta = {c: rng.uniform(0.0005, 0.02) for c in siblings}
        others = [str(c) for c in rng_ext.choice([c for c in ALL_CATS if c not in region_cats],
                                                 size=int(rng_ext.integers(1, 3)), replace=False)]
        ext_share = max(rng_ext.uniform(0.05, 0.15) - sum(beta.values()), 0.005)
        gamma = dict(zip(others, ext_share * rng_ext.dirichlet(np.ones(len(others)))))
        v0 = base_vol.sum()
        for s in range(n_scen):
            if s == base_idx:
                delta = np.zeros(n_prod)
            else:
                moved = rng.random(n_prod) < 0.45
                delta = np.where(moved, rng.uniform(0.005, PMAX, n_prod), 0.0)
            sim_price = base_price * (1 + delta)
            opt_vol = base_vol * (1 + delta) ** elasticity * (1 + rng.normal(0, 0.003, n_prod) * (delta > 0))
            rev = (sim_price * opt_vol).sum()
            market = market0 * (1 + 0.35 * (rev / (base_price * base_vol).sum() - 1)) * (1 + rng.normal(0, 0.004) * (s != base_idx))
            sigma = rev / market
            for i in range(n_prod):
                product_rows.append((region, cat, s, f"P{pid + i:04d}", round(base_price[i], 4), round(sim_price[i], 4),
                                     round(base_vol[i], 4), round(opt_vol[i], 4), round(sigma0, 6), round(sigma, 6)))
            lost = max(0.0, v0 - opt_vol.sum())
            vtm = {f"vtm_{c.lower()}": 0.0 for c in ALL_CATS}
            for c in siblings:
                vtm[f"vtm_{c.lower()}"] = round(-beta[c] * lost * rng.uniform(0.5, 1.5), 4)
            for c in others:
                sign = 1.0 if rng_ext.random() < 0.05 else -1.0
                vtm[f"vtm_{c.lower()}"] = round(sign * gamma[c] * lost * rng_ext.uniform(0.5, 1.5), 4)
            summary_rows.append({"region": region, "category": cat, "scenario": s, **vtm})
        pid += n_prod
    products = pd.DataFrame(product_rows, columns=["region", "category", "scenario", "product_id", "base_price",
                                                   "sim_price", "base_volume", "opt_volume", "base_value_share",
                                                   "opt_value_share"])
    summary = pd.DataFrame(summary_rows)
    return products, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join("data", "synthetic"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    products, summary = generate(a.seed)
    products.to_csv(os.path.join(a.out, "scenario_products.csv"), index=False)
    summary.to_csv(os.path.join(a.out, "scenario_summary.csv"), index=False)
    print(f"groups={products.groupby(['region', 'category']).ngroups} scenarios={len(summary)} rows={len(products)}")


if __name__ == "__main__":
    main()
