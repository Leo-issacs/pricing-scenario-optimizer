"""Monte Carlo robustness under demand uncertainty: lognormal factors (mean 1) per region and per group.

The factors have mean 1 and do not depend on the decision, and revenue is linear in them (with transfers,
each transfer scales with the factor of the group that sends it), so E[revenue] equals the nominal revenue
up to sampling noise. The simulation is useful for the probability of staying inside the WPI window,
not for re-ranking portfolios by expected revenue.
"""
import numpy as np

from .model import WINDOW


def demand_factors(m, n, seed, sigma_region=0.05, sigma_group=0.03):
    rng = np.random.default_rng(seed)
    region_idx = [m.regions.index(r) for r, _ in m.groups]
    fr = rng.lognormal(-sigma_region ** 2 / 2, sigma_region, size=(n, len(m.regions)))
    fg = rng.lognormal(-sigma_group ** 2 / 2, sigma_group, size=(n, m.G))
    return fr[:, region_idx] * fg


def simulate(m, x, w, F, transfers=False):
    Rg = np.array([m.R[g][x[g]] for g in range(m.G)]); Ag = np.array([m.A[g][x[g]] for g in range(m.G)])
    sR, sA = F @ Rg, F @ Ag
    if transfers:
        Vg = np.array([m.V[g][x[g]] for g in range(m.G)])
        T = np.zeros((len(F), m.G))
        for g, h, tau in m.links:
            T[:, h] += F[:, g] * tau[x[g]]
        sR = sR + T @ (Rg / Vg) + F @ np.array([m.ext_R[g][x[g]] for g in range(m.G)])
        sA = sA + T @ (Ag / Vg)
    wpi = 100 * sA / sR
    half = 1.96 * sR.std() / np.sqrt(len(sR))
    return {"expected_revenue": float(sR.mean()), "ci95": [float(sR.mean() - half), float(sR.mean() + half)],
            "std": float(sR.std()), "p_window": float(np.mean((wpi >= w) & (wpi <= w + WINDOW))),
            "wpi_p5": float(np.percentile(wpi, 5)), "wpi_p95": float(np.percentile(wpi, 95))}
