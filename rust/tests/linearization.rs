//! The linearised MILP must return exactly the best portfolio found by brute force.

use pricing_opt::exact;
use pricing_opt::memetic::{self, Params};
use pricing_opt::model::{Model, TOL, Transfers, violation};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Random small instance: `g` groups with `s` scenarios each, scenario 0 = no price change.
fn tiny(seed: u64, g: usize, s: usize) -> Model {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let (mut r, mut a, mut v, mut m, mut sig, mut l, mut sh) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..g {
        let base: f64 = rng.gen_range(50.0..150.0);
        let (mut rr, mut aa) = (vec![base], vec![0.0]);
        for _ in 1..s {
            let dp: f64 = rng.gen_range(0.0..0.10);
            let el: f64 = rng.gen_range(-2.0..-0.5);
            let rev = base * (1.0 + dp) * (1.0 + dp).powf(el);
            rr.push(rev);
            aa.push(dp * rev);
        }
        v.push(rr.iter().map(|x| x / 10.0).collect());
        m.push(rr.iter().map(|x| x * 2.0).collect());
        sig.push(vec![0.5; s]);
        l.push(vec![0.0; s]);
        sh.push(vec![0.0; s]);
        r.push(rr);
        a.push(aa);
    }
    Model {
        groups: (0..g).map(|i| ("R01".into(), format!("C{i:02}"))).collect(),
        categories: (0..g).map(|i| format!("C{i:02}")).collect(),
        regions: vec!["R01".into()],
        r, a, v, m, sig, l, x0: vec![0; g], sig_base: vec![0.5; g], r_base: vec![100.0; g],
        priority: vec![], shortfall: sh, transfers: Transfers::default(),
    }
}

fn brute_force(m: &Model, w: f64) -> Option<f64> {
    let g = m.n_groups();
    let total: usize = (0..g).map(|i| m.n_scen(i)).product();
    let mut best: Option<f64> = None;
    for code in 0..total {
        let mut c = code;
        let x: Vec<usize> = (0..g).map(|i| { let s = c % m.n_scen(i); c /= m.n_scen(i); s }).collect();
        let t = m.totals(&x);
        if violation(t.r, t.a, t.short, w, 0.0) <= TOL {
            best = Some(best.map_or(t.r, |b: f64| b.max(t.r)));
        }
    }
    best
}

#[test]
fn milp_matches_brute_force() {
    for seed in 0..20 {
        let m = tiny(seed, 4, 6);
        for w in [0.0, 1.0, 2.0, 3.0, 5.0, 9.0] {
            let bf = brute_force(&m, w);
            let ex = exact::solve(&m, w, 0.0, 0.0, 30.0);
            match (bf, &ex.solution) {
                (Some(b), Some(sol)) => assert!((b - sol.revenue).abs() <= 1e-7 * b, "seed {seed} w {w}: {b} vs {}", sol.revenue),
                (None, None) => assert_eq!(ex.status, "infeasible"),
                other => panic!("seed {seed} w {w}: mismatch {other:?} status {}", ex.status),
            }
        }
    }
}

#[test]
fn memetic_returns_feasible_solutions() {
    let m = tiny(1, 6, 8);
    for w in [0.0, 1.0, 2.0] {
        if brute_force(&m, w).is_none() {
            continue;
        }
        let r = memetic::run(&m, Params { target: w, margin: 0.0, lambda: 0.0, memetic: true, generations: 30 }, 0);
        assert!(m.describe(&r.x, w, 0.0).feasible, "target {w}");
    }
}

/// [`tiny`] with volume transfers of both signs between every pair of groups and to a non-optimised
/// category, prices that change with the scenario, and one priority group that protects its value share.
fn tiny_transfers(seed: u64, g: usize, s: usize) -> Model {
    let mut m = tiny(seed, g, s);
    let mut rng = ChaCha8Rng::seed_from_u64(1000 + seed);
    for i in 0..g {
        for k in 0..s {
            m.v[i][k] = m.r[i][k] / (10.0 * (1.0 + m.a[i][k] / m.r[i][k]));
        }
        for h in (0..g).filter(|&h| h != i) {
            let tau = (0..s).map(|k| if k == 0 { 0.0 } else { rng.gen_range(-0.6..0.2) }).collect();
            m.transfers.links.push((i, h, tau));
        }
        let ext: Vec<f64> = (0..s).map(|k| if k == 0 { 0.0 } else { rng.gen_range(-0.5..0.05) }).collect();
        m.transfers.ext_revenue.push(ext.iter().map(|v| 9.0 * v).collect());
        m.transfers.ext_volume.push(ext);
    }
    m.priority = vec![0];
    m
}

fn brute_force_transfers(m: &Model, w: f64) -> Option<(f64, Vec<usize>)> {
    let g = m.n_groups();
    let total: usize = (0..g).map(|i| m.n_scen(i)).product();
    let mut best: Option<(f64, Vec<usize>)> = None;
    for code in 0..total {
        let mut c = code;
        let x: Vec<usize> = (0..g).map(|i| { let s = c % m.n_scen(i); c /= m.n_scen(i); s }).collect();
        let t = m.describe_transfers(&x, w, 0.0).transfers.unwrap();
        if t.feasible && best.as_ref().is_none_or(|(b, _)| t.revenue > *b) {
            best = Some((t.revenue, x));
        }
    }
    best
}

#[test]
fn milp_with_transfers_matches_brute_force() {
    for seed in 0..20 {
        let m = tiny_transfers(seed, 4, 6);
        for w in [0.0, 1.0, 2.0, 3.0, 5.0, 9.0] {
            let bf = brute_force_transfers(&m, w);
            let ex = exact::solve_transfers(&m, w, 0.0, 30.0);
            match (&bf, &ex.solution) {
                (Some((b, xb)), Some(sol)) => {
                    let r = sol.transfers.as_ref().unwrap().revenue;
                    assert!((b - r).abs() <= 1e-7 * b, "seed {seed} w {w}: {b} vs {r}");
                    assert_eq!(xb, &sol.x, "seed {seed} w {w}");
                    // w = T x at the solution: the McCormick envelope is exact
                    assert!(ex.linearization_gap.unwrap() <= 1e-6, "seed {seed} w {w}: {:?}", ex.linearization_gap);
                }
                (None, None) => assert_eq!(ex.status, "infeasible"),
                other => panic!("seed {seed} w {w}: mismatch {other:?} status {}", ex.status),
            }
        }
    }
}
