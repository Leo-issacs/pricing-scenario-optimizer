//! Memetic algorithm (repair + steepest-ascent local search + Deb's feasibility rules)
//! and the partner's baseline genetic algorithm (binary penalty).
//!
//! Same operators and parameters as the Python reference; only the random number
//! generator differs (ChaCha8 instead of Mersenne Twister), so individual runs are not
//! bit-identical but their distributions are comparable.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

use crate::model::{Model, TOL, Totals, violation};

pub const POP: usize = 40;
pub const P_CROSS: f64 = 0.9;
pub const P_LOCAL: f64 = 0.2;

#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub target: f64,
    pub margin: f64,
    pub lambda: f64,
    pub memetic: bool,
    pub generations: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RunResult {
    pub x: Vec<usize>,
    pub evaluations: u64,
    /// Best feasible objective per generation (None while no feasible individual exists).
    pub history: Vec<Option<f64>>,
}

struct Ctx<'a> {
    m: &'a Model,
    p: Params,
    evals: u64,
}

impl Ctx<'_> {
    #[inline]
    fn objective(&self, t: &Totals) -> f64 {
        t.r - self.p.lambda * t.l
    }

    fn evaluate(&self, x: &[usize]) -> (f64, f64) {
        let t = self.m.totals(x);
        (self.objective(&t), violation(t.r, t.a, t.short, self.p.target, self.p.margin))
    }

    /// Greedy single-group moves that reduce the violation the most (ties: higher objective).
    fn repair(&mut self, mut x: Vec<usize>) -> Vec<usize> {
        let (m, p) = (self.m, self.p);
        for _ in 0..60 {
            let t = m.totals(&x);
            let viol = violation(t.r, t.a, t.short, p.target, p.margin);
            if viol <= TOL {
                break;
            }
            let (mut best_v, mut best_o, mut best) = (viol, 0.0, None);
            for g in 0..m.n_groups() {
                let e = x[g];
                for s in 0..m.n_scen(g) {
                    if s == e {
                        continue;
                    }
                    let nr = t.r - m.r[g][e] + m.r[g][s];
                    let na = t.a - m.a[g][e] + m.a[g][s];
                    let nl = t.l - m.l[g][e] + m.l[g][s];
                    let ns = t.short - m.shortfall[g][e] + m.shortfall[g][s];
                    let v = violation(nr, na, ns, p.target, p.margin);
                    let o = nr - p.lambda * nl;
                    self.evals += 1;
                    if v < best_v || (v == best_v && best.is_some() && o > best_o) {
                        best_v = v;
                        best_o = o;
                        best = Some((g, s));
                    }
                }
            }
            match best {
                Some((g, s)) => x[g] = s,
                None => break,
            }
        }
        x
    }

    /// Best-improvement local search over single-group moves, staying feasible.
    fn local_search(&mut self, mut x: Vec<usize>) -> Vec<usize> {
        let (m, p) = (self.m, self.p);
        let (mut current, viol) = self.evaluate(&x);
        if viol > TOL {
            return x;
        }
        loop {
            let t = m.totals(&x);
            let (mut best_o, mut best) = (current, None);
            for g in 0..m.n_groups() {
                let e = x[g];
                for s in 0..m.n_scen(g) {
                    if s == e {
                        continue;
                    }
                    let nr = t.r - m.r[g][e] + m.r[g][s];
                    let na = t.a - m.a[g][e] + m.a[g][s];
                    let nl = t.l - m.l[g][e] + m.l[g][s];
                    let ns = t.short - m.shortfall[g][e] + m.shortfall[g][s];
                    self.evals += 1;
                    if violation(nr, na, ns, p.target, p.margin) <= TOL {
                        let o = nr - p.lambda * nl;
                        if o > best_o * (1.0 + 1e-12) {
                            best_o = o;
                            best = Some((g, s));
                        }
                    }
                }
            }
            match best {
                Some((g, s)) => {
                    x[g] = s;
                    current = best_o;
                }
                None => return x,
            }
        }
    }
}

/// Deb's rules for the memetic; the baseline treats every infeasible solution as equal.
#[inline]
fn better(o1: f64, v1: f64, o2: f64, v2: f64, memetic: bool) -> bool {
    match (v1 <= TOL, v2 <= TOL) {
        (true, true) => o1 > o2,
        (true, false) => true,
        (false, true) => false,
        (false, false) => memetic && v1 < v2,
    }
}

pub fn run(m: &Model, p: Params, seed: u64) -> RunResult {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut ctx = Ctx { m, p, evals: 0 };
    let gn = m.n_groups();
    let mut pop: Vec<Vec<usize>> = Vec::with_capacity(POP);
    pop.push(m.x0.clone());
    for _ in 1..POP {
        pop.push((0..gn).map(|g| rng.gen_range(0..m.n_scen(g))).collect());
    }
    if p.memetic {
        for ind in pop.iter_mut() {
            let mut y = ctx.repair(std::mem::take(ind));
            if rng.gen_bool(P_LOCAL) {
                y = ctx.local_search(y);
            }
            *ind = y;
        }
    }
    let mut history = Vec::with_capacity(p.generations);
    let mut best = 0;
    for generation in 0..=p.generations {
        let scores: Vec<(f64, f64)> = pop.iter().map(|x| ctx.evaluate(x)).collect();
        ctx.evals += POP as u64;
        best = 0;
        for n in 1..POP {
            if better(scores[n].0, scores[n].1, scores[best].0, scores[best].1, p.memetic) {
                best = n;
            }
        }
        if generation == p.generations {
            break;
        }
        let mut second = if best == 0 { 1 } else { 0 };
        for n in 0..POP {
            if n != best && better(scores[n].0, scores[n].1, scores[second].0, scores[second].1, p.memetic) {
                second = n;
            }
        }
        history.push((scores[best].1 <= TOL).then_some(scores[best].0));
        let mut next = vec![pop[best].clone(), pop[second].clone()];
        while next.len() < POP {
            let tournament = |rng: &mut ChaCha8Rng| {
                let (a, b) = (rng.gen_range(0..POP), rng.gen_range(0..POP));
                if better(scores[a].0, scores[a].1, scores[b].0, scores[b].1, p.memetic) { a } else { b }
            };
            let (i1, i2) = (tournament(&mut rng), tournament(&mut rng));
            let mut child: Vec<usize> = if rng.gen_bool(P_CROSS) {
                (0..gn).map(|g| if rng.gen_bool(0.5) { pop[i1][g] } else { pop[i2][g] }).collect()
            } else {
                pop[i1].clone()
            };
            for g in 0..gn {
                if rng.gen_bool(1.0 / gn as f64) {
                    child[g] = rng.gen_range(0..m.n_scen(g));
                }
            }
            if p.memetic {
                child = ctx.repair(child);
                if rng.gen_bool(P_LOCAL) {
                    child = ctx.local_search(child);
                }
            }
            next.push(child);
        }
        pop = next;
    }
    let mut x = pop.swap_remove(best);
    if p.memetic {
        x = ctx.local_search(x);
    }
    RunResult { x, evaluations: ctx.evals, history }
}
