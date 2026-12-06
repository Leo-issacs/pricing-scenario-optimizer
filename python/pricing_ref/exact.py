"""Exact MILP. The WPI ratio window becomes linear after multiplying by total revenue (> 0).

With transfers=True the volume group h receives from the other categories of its region,
T_h = sum_g sum_s tau_gs,h x_gs, is a variable valued at the price of the scenario chosen in h. The bilinear
term w_hu = T_h x_hu is linearised exactly (x is binary) with McCormick's four inequalities on the bounds
L_h <= T_h <= U_h, plus the valid equality sum_u w_hu = T_h.
"""
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, lil_matrix

from .model import EPS_VS, WINDOW, describe


def solve(m, w, d=0.0, lam=0.0, time_limit=60.0, transfers=False):
    if transfers:
        if lam:
            raise ValueError("lam is the legacy cannibalisation penalty and cannot be combined with transfers")
        return _solve_transfers(m, w, d, time_limit)
    fR, fA, fL = (np.concatenate([np.array(z[g]) for g in range(m.G)]) for z in (m.R, m.A, m.L))
    start = np.cumsum([0] + m.n_scen)
    N = int(start[-1])
    ub = np.ones(N)
    for g in m.priority:
        for s in range(m.n_scen[g]):
            if m.SIG[g][s] < m.sig_base[g] - EPS_VS:
                ub[start[g] + s] = 0
    one = lil_matrix((m.G, N))
    for g in range(m.G):
        one[g, start[g]:start[g + 1]] = 1
    lo, hi = w + d, w + WINDOW - d
    cons = [LinearConstraint(one, 1, 1),
            LinearConstraint(np.vstack([100 * fA - lo * fR, 100 * fA - hi * fR]), [0, -np.inf], [np.inf, 0])]
    t0 = time.perf_counter()
    sol = milp(-(fR - lam * fL), constraints=cons, integrality=np.ones(N), bounds=Bounds(0, ub),
               options={"mip_rel_gap": 1e-9, "time_limit": time_limit})
    elapsed = time.perf_counter() - t0
    if sol.x is None:
        return {"status": "infeasible" if sol.status == 2 else "no_solution", "time": elapsed}
    z = np.round(sol.x)
    x = [int(np.argmax(z[start[g]:start[g + 1]])) for g in range(m.G)]
    out = describe(m, x, w, d)
    out.update({"status": "optimal" if sol.status == 0 else "time_limit", "time": elapsed})
    return out


def transfer_problem(m, w, d=0.0):
    """Columns [x (N binaries), w (N), T (G)]; returns objective, constraint matrix and bounds."""
    G = m.G
    fR, fA, fV, fM = (np.concatenate([np.array(z[g], dtype=float) for g in range(G)]) for z in (m.R, m.A, m.V, m.M))
    start = np.cumsum([0] + m.n_scen)
    N = int(start[-1])
    W, T = N, 2 * N
    grp = np.repeat(np.arange(G), m.n_scen)
    Lb, Ub = np.zeros(G), np.zeros(G)
    inflow = [[] for _ in range(G)]
    for g, h, tau in m.links:
        Lb[h] += min(tau); Ub[h] += max(tau)
        inflow[h] += zip(range(start[g], start[g + 1]), tau)
    rows, cols, vals, lo, hi = [], [], [], [], []

    def row(c, v, l, u):
        rows.extend([len(lo)] * len(c)); cols.extend(c); vals.extend(v); lo.append(l); hi.append(u)

    for g in range(G):                                          # one scenario per group
        row(range(start[g], start[g + 1]), [1.0] * m.n_scen[g], 1, 1)
    for h in range(G):                                          # T_h = sum tau x
        row([c for c, _ in inflow[h]] + [T + h], [v for _, v in inflow[h]] + [-1.0], 0, 0)
    for i in range(N):                                          # McCormick envelope of w = T x
        h = grp[i]; l, u = Lb[h], Ub[h]
        row([W + i, i], [1.0, -u], -np.inf, 0)                  # w <= U x
        row([W + i, i], [1.0, -l], 0, np.inf)                   # w >= L x
        row([W + i, T + h, i], [1.0, -1.0, -l], -np.inf, -l)    # w <= T - L (1 - x)
        row([W + i, T + h, i], [1.0, -1.0, -u], -u, np.inf)     # w >= T - U (1 - x)
    for h in range(G):                                          # valid equality: sum_u w_hu = T_h
        row(list(range(W + start[h], W + start[h + 1])) + [T + h], [1.0] * m.n_scen[h] + [-1.0], 0, 0)
    for g in m.priority:                                        # value share including the received volume
        k = m.sig_base[g] - EPS_VS
        s = slice(start[g], start[g + 1])
        row(list(range(start[g], start[g + 1])) + list(range(W + start[g], W + start[g + 1])),
            list(fR[s] - k * fM[s]) + list((1 - k) * fR[s] / fV[s]), 0, np.inf)
    cR, cA = np.zeros(2 * N + G), np.zeros(2 * N + G)           # revenue R' and WPI numerator A'
    cR[:N] = fR + np.concatenate(m.ext_R); cR[W:T] = fR / fV
    cA[:N] = fA; cA[W:T] = fA / fV
    nz = np.flatnonzero((cR != 0) | (cA != 0))
    row(nz, 100 * cA[nz] - (w + d) * cR[nz], 0, np.inf)
    row(nz, 100 * cA[nz] - (w + WINDOW - d) * cR[nz], -np.inf, 0)
    A = coo_matrix((vals, (rows, cols)), shape=(len(lo), 2 * N + G)).tocsr()
    lb = np.concatenate([np.zeros(N), np.minimum(Lb, 0)[grp], Lb])
    ub = np.concatenate([np.ones(N), np.maximum(Ub, 0)[grp], Ub])
    return cR, A, np.array(lo), np.array(hi), lb, ub, start


def _solve_transfers(m, w, d, time_limit):
    cR, A, lo, hi, lb, ub, start = transfer_problem(m, w, d)
    N = int(start[-1])
    t0 = time.perf_counter()
    sol = milp(-cR, constraints=LinearConstraint(A, lo, hi), integrality=np.r_[np.ones(N), np.zeros(N + m.G)],
               bounds=Bounds(lb, ub), options={"mip_rel_gap": 1e-9, "time_limit": time_limit})
    elapsed = time.perf_counter() - t0
    if sol.x is None:
        return {"status": "infeasible" if sol.status == 2 else "no_solution", "time": elapsed}
    x = [int(np.argmax(sol.x[start[g]:start[g + 1]])) for g in range(m.G)]
    grp = np.repeat(np.arange(m.G), m.n_scen)
    out = describe(m, x, w, d, transfers=True)
    out.update({"status": "optimal" if sol.status == 0 else "time_limit", "time": elapsed,
                "objective": float(-sol.fun),
                # |w - T x| at the solution: 0 when the linearisation is exact
                "linearization_gap": float(np.abs(sol.x[N:2 * N] - sol.x[2 * N:][grp] * sol.x[:N]).max())})
    return out
