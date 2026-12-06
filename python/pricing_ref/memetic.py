"""Memetic algorithm (repair + local search + Deb's feasibility rules) and the partner's baseline GA
(binary penalty: every infeasible solution is worth the same)."""
import random

from .model import totals, violation, vs_shortfall

POP = 40
P_CROSS = 0.9
P_LOCAL = 0.2


def _objective(sR, sL, lam):
    return sR - lam * sL


def evaluate(m, x, w, lam, d):
    sR, sA, sV, sM, sL = totals(m, x)
    short = sum(vs_shortfall(m, g, x[g]) for g in range(m.G))
    return _objective(sR, sL, lam), violation(sR, sA, short, w, d)


def repair(m, x, w, lam, d, counter):
    x = list(x)
    for _ in range(60):
        o, viol = evaluate(m, x, w, lam, d)
        if viol <= 1e-9:
            break
        sR, sA, sV, sM, sL = totals(m, x)
        short = sum(vs_shortfall(m, g, x[g]) for g in range(m.G))
        best_v, best_o, best_g, best_s = viol, 0.0, -1, -1
        for g in range(m.G):
            e = x[g]
            for s in range(m.n_scen[g]):
                if s == e:
                    continue
                nR = sR - m.R[g][e] + m.R[g][s]; nA = sA - m.A[g][e] + m.A[g][s]
                nL = sL - m.L[g][e] + m.L[g][s]
                ns = short - vs_shortfall(m, g, e) + vs_shortfall(m, g, s)
                v = violation(nR, nA, ns, w, d)
                o = _objective(nR, nL, lam)
                counter[0] += 1
                if v < best_v or (v == best_v and best_g >= 0 and o > best_o):
                    best_v, best_o, best_g, best_s = v, o, g, s
        if best_g == -1:
            break
        x[best_g] = best_s
    return x


def local_search(m, x, w, lam, d, counter):
    x = list(x)
    current, viol = evaluate(m, x, w, lam, d)
    if viol > 1e-9:
        return x
    improved = True
    while improved:
        improved = False
        sR, sA, sV, sM, sL = totals(m, x)
        short = sum(vs_shortfall(m, g, x[g]) for g in range(m.G))
        best_o, best_g, best_s = current, -1, -1
        for g in range(m.G):
            e = x[g]
            for s in range(m.n_scen[g]):
                if s == e:
                    continue
                nR = sR - m.R[g][e] + m.R[g][s]; nA = sA - m.A[g][e] + m.A[g][s]
                nL = sL - m.L[g][e] + m.L[g][s]
                ns = short - vs_shortfall(m, g, e) + vs_shortfall(m, g, s)
                counter[0] += 1
                if violation(nR, nA, ns, w, d) <= 1e-9:
                    o = _objective(nR, nL, lam)
                    if o > best_o * (1 + 1e-12):
                        best_o, best_g, best_s = o, g, s
        if best_g >= 0:
            x[best_g] = best_s
            current = best_o
            improved = True
    return x


def better(o1, v1, o2, v2, memetic):
    if v1 <= 1e-9 and v2 <= 1e-9:
        return o1 > o2
    if v1 <= 1e-9:
        return True
    if v2 <= 1e-9:
        return False
    return v1 < v2 if memetic else False


def run(m, w, seed, memetic=True, generations=None, d=0.0, lam=0.0):
    rng = random.Random(seed)
    counter = [0]
    n_gen = generations if generations is not None else (100 if memetic else 50000)
    G = m.G
    pop = [list(m.x0)] + [[rng.randrange(m.n_scen[g]) for g in range(G)] for _ in range(POP - 1)]
    if memetic:
        for n in range(POP):
            pop[n] = repair(m, pop[n], w, lam, d, counter)
            if rng.random() < P_LOCAL:
                pop[n] = local_search(m, pop[n], w, lam, d, counter)
    history = []
    best = 0
    for gen in range(n_gen + 1):
        objs, viols = [], []
        for x in pop:
            o, v = evaluate(m, x, w, lam, d)
            counter[0] += 1
            objs.append(o); viols.append(v)
        best = 0
        for n in range(1, POP):
            if better(objs[n], viols[n], objs[best], viols[best], memetic):
                best = n
        second = 1 if best == 0 else 0
        for n in range(POP):
            if n != best and better(objs[n], viols[n], objs[second], viols[second], memetic):
                second = n
        if gen == n_gen:
            break
        history.append(objs[best] if viols[best] <= 1e-9 else None)
        new = [pop[best], pop[second]]
        while len(new) < POP:
            a, b = rng.randrange(POP), rng.randrange(POP)
            p1 = pop[a] if better(objs[a], viols[a], objs[b], viols[b], memetic) else pop[b]
            a, b = rng.randrange(POP), rng.randrange(POP)
            p2 = pop[a] if better(objs[a], viols[a], objs[b], viols[b], memetic) else pop[b]
            child = [p1[g] if rng.random() < 0.5 else p2[g] for g in range(G)] if rng.random() < P_CROSS else list(p1)
            for g in range(G):
                if rng.random() < 1 / G:
                    child[g] = rng.randrange(m.n_scen[g])
            if memetic:
                child = repair(m, child, w, lam, d, counter)
                if rng.random() < P_LOCAL:
                    child = local_search(m, child, w, lam, d, counter)
            new.append(child)
        pop = new
    x = pop[best]
    if memetic:
        x = local_search(m, x, w, lam, d, counter)
    return x, history, counter[0]
