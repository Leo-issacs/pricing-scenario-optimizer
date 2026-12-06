"""Problem data: aggregates product rows into scenario-level coefficients per region-category group."""
from dataclasses import dataclass, field
import os

import numpy as np
import pandas as pd

WINDOW = 1.0      # width of the WPI window (percentage points)
EPS_VS = 0.005    # max value-share loss allowed in priority groups


@dataclass
class Model:
    groups: list                 # [(region, category)]
    categories: list
    regions: list
    R: list                      # revenue per group/scenario
    A: list                      # revenue-weighted price change per group/scenario
    V: list                      # volume
    M: list                      # implied market size (revenue / value share)
    SIG: list                    # value share
    L: list                      # cannibalisation cost (MXN) towards sibling categories
    n_scen: list
    x0: list                     # no-change scenario per group
    sig_base: list
    R_base: list
    priority: list               # groups where value share is protected
    kappa: list = field(default_factory=list)
    rho: list = field(default_factory=list)
    links: list = field(default_factory=list)    # (g, h, tau): volume group g sends to optimised group h, per scenario of g
    ext_V: list = field(default_factory=list)    # volume sent to categories not optimised in the region
    ext_R: list = field(default_factory=list)    # that volume at the category's mean base price where it is optimised

    @property
    def G(self):
        return len(self.groups)


def _quantile_linear(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo = int(np.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def load(data_dir):
    prod = pd.read_csv(os.path.join(data_dir, "scenario_products.csv"))
    summ = pd.read_csv(os.path.join(data_dir, "scenario_summary.csv"))
    prod["revenue"] = prod["sim_price"] * prod["opt_volume"]
    prod["revenue_base"] = prod["base_price"] * prod["base_volume"]
    prod["change"] = prod["sim_price"] / prod["base_price"] - 1
    prod["a"] = prod["change"] * prod["revenue"]
    keys = ["region", "category", "scenario"]
    agg = prod.groupby(keys).agg(revenue=("revenue", "sum"), volume=("opt_volume", "sum"), a=("a", "sum"),
                                 revenue_base=("revenue_base", "sum"), volume_base=("base_volume", "sum"),
                                 sigma=("opt_value_share", "first"), sigma_base=("base_value_share", "first"),
                                 change_max=("change", "max")).reset_index()
    agg["market"] = agg["revenue"] / agg["sigma"]

    categories = sorted(prod["category"].unique())
    regions = sorted(prod["region"].unique())
    groups = sorted(set(zip(agg["region"], agg["category"])))
    R, V, A, M, SIG, TAU, n_scen, x0, sig_base, R_base, unit_price = ([] for _ in range(11))
    for r, c in groups:
        sub = agg[(agg["region"] == r) & (agg["category"] == c)].sort_values("scenario")
        assert list(sub["scenario"]) == list(range(len(sub)))
        R.append(sub["revenue"].tolist()); V.append(sub["volume"].tolist()); A.append(sub["a"].tolist())
        M.append(sub["market"].tolist()); SIG.append(sub["sigma"].tolist()); n_scen.append(len(sub))
        changes = sub["change_max"].tolist()
        base = changes.index(min(changes))
        assert changes[base] == 0
        x0.append(base)
        sig_base.append(sub["sigma_base"].iloc[0])
        R_base.append(sub["revenue_base"].iloc[base])
        unit_price.append(sub["revenue_base"].iloc[base] / sub["volume_base"].iloc[base])
        s2 = summ[(summ["region"] == r) & (summ["category"] == c)].sort_values("scenario")
        TAU.append([s2["vtm_" + cat.lower()].tolist() for cat in categories])

    G, k = len(groups), len(categories)
    cats_of = {r: [c for rr, c in groups if rr == r] for r in regions}
    region_of = {c: r for r, c in groups}
    kappa = [[0.0] * k for _ in range(k)]
    for g in range(G):
        i = categories.index(groups[g][1])
        for j in range(k):
            if j != i:
                kappa[i][j] += sum(abs(v) for v in TAU[g][j])
    for i in range(k):
        tot = sum(kappa[i])
        if tot > 0:
            kappa[i] = [v / tot for v in kappa[i]]
    rho = [[0.0] * k for _ in range(k)]
    for i in range(k):
        c = categories[i]
        sib = [categories.index(c2) for c2 in cats_of[region_of[c]] if c2 != c]
        mean = sum(kappa[i][j] for j in sib) / len(sib) if sib else 0
        for j in sib:
            if mean > 0:
                ratio = kappa[i][j] / mean
                rho[i][j] = 1.0 if ratio >= 1.25 else (0.5 if ratio >= 0.75 else 0.25)
    L = []
    for g in range(G):
        r, c = groups[g]
        i = categories.index(c)
        costs = []
        for s in range(n_scen[g]):
            cost = 0.0
            for c2 in cats_of[r]:
                if c2 != c:
                    j = categories.index(c2)
                    h = groups.index((r, c2))
                    cost += rho[i][j] * unit_price[h] * max(0.0, -TAU[g][j][s])
            costs.append(cost)
        L.append(costs)

    vol_base = [R_base[g] / unit_price[g] for g in range(G)]
    cat_price = {c: sum(R_base[g] for g in range(G) if groups[g][1] == c) /
                 sum(vol_base[g] for g in range(G) if groups[g][1] == c) for c in categories}
    index = {gr: g for g, gr in enumerate(groups)}
    links, ext_V, ext_R = [], [], []
    for g, (r, c) in enumerate(groups):
        eV, eR = np.zeros(n_scen[g]), np.zeros(n_scen[g])
        for j, c2 in enumerate(categories):
            tau = np.array(TAU[g][j], dtype=float)
            if c2 == c or not tau.any():
                continue
            if (r, c2) in index:
                links.append((g, index[(r, c2)], tau.tolist()))
            else:
                eV += tau
                eR += cat_price[c2] * tau
        ext_V.append(eV.tolist()); ext_R.append(eR.tolist())

    pi = [(1 - sig_base[g]) * R_base[g] / sum(R_base) for g in range(G)]
    cut = _quantile_linear(pi, 0.75)
    priority = [g for g in range(G) if pi[g] >= cut]
    return Model(groups, categories, regions, R, A, V, M, SIG, L, n_scen, x0, sig_base, R_base, priority, kappa, rho,
                 links, ext_V, ext_R)


def totals(m, x):
    sR = sA = sV = sM = sL = 0.0
    for g in range(m.G):
        s = x[g]
        sR += m.R[g][s]; sA += m.A[g][s]; sV += m.V[g][s]; sM += m.M[g][s]; sL += m.L[g][s]
    return sR, sA, sV, sM, sL


def vs_shortfall(m, g, s):
    if g in m.priority:
        return max(0.0, m.sig_base[g] - EPS_VS - m.SIG[g][s])
    return 0.0


def violation(sR, sA, shortfall, w, d=0.0):
    wpi = 100 * sA / sR
    return max(0.0, w + d - wpi) + max(0.0, wpi - (w + WINDOW - d)) + 100 * shortfall


def transfer_totals(m, x, F=None):
    """Totals with volume transfers. F: demand factor per group (None = nominal). A transfer scales with the
    factor of the group that sends it and is valued at the price of the scenario chosen in the destination."""
    F = np.ones(m.G) if F is None else np.asarray(F, dtype=float)
    R, A, V, M = (np.array([z[g][x[g]] for g in range(m.G)]) for z in (m.R, m.A, m.V, m.M))
    T = np.zeros(m.G)
    for g, h, tau in m.links:
        T[h] += F[g] * tau[x[g]]
    ext_V = sum(F[g] * m.ext_V[g][x[g]] for g in range(m.G))
    ext_R = sum(F[g] * m.ext_R[g][x[g]] for g in range(m.G))
    own = F * R + R / V * T                       # each group's revenue including the volume it receives
    revenue = own.sum() + ext_R
    sA = F @ A + (A / V) @ T
    return {"revenue": revenue, "a": sA, "wpi": 100 * sA / revenue, "volume_to_optimised": T.sum(),
            "volume_to_other": ext_V, "value_to_optimised": (R / V) @ T, "value_to_other": ext_R,
            "value_share": own / (M - R + own)}  # competitors' sales do not move


def describe(m, x, w, d=0.0, transfers=False):
    sR, sA, sV, sM, sL = totals(m, x)
    short = sum(vs_shortfall(m, g, x[g]) for g in range(m.G))
    out = {"x": list(map(int, x)), "wpi": 100 * sA / sR, "revenue": sR, "volume": sV, "value_share": sR / sM,
           "cannibalisation": sL, "feasible": violation(sR, sA, short, w) <= 1e-9,
           "feasible_margin": violation(sR, sA, short, w, d) <= 1e-9}
    if transfers:
        t = transfer_totals(m, x)
        short = sum(max(0.0, m.sig_base[g] - EPS_VS - t["value_share"][g]) for g in m.priority)
        out["transfers"] = {k: float(t[k]) for k in ("revenue", "wpi", "volume_to_optimised", "volume_to_other",
                                                     "value_to_optimised", "value_to_other")}
        out["transfers"].update(feasible=violation(t["revenue"], t["a"], short, w) <= 1e-9,
                                feasible_margin=violation(t["revenue"], t["a"], short, w, d) <= 1e-9)
    return out
