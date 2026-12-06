//! Exact model solved with HiGHS.
//!
//! The WPI is a ratio, `WPI(x) = 100 * A(x) / R(x)`, but because total revenue `R(x)` is
//! always positive the window `lo <= WPI(x) <= hi` is equivalent to two linear constraints:
//! `sum (100 a_gs - lo r_gs) x_gs >= 0` and `sum (100 a_gs - hi r_gs) x_gs <= 0`.
//! Together with "one scenario per group" this is a multiple-choice knapsack.
//!
//! [`solve_transfers`] makes the volume transfers between categories variables: `T_h`, the volume
//! group `h` receives, and `w_hu = T_h x_hu`, linearised exactly with McCormick's inequalities.

use std::time::Instant;

use highs::{HighsModelStatus, RowProblem, Sense};
use serde::Serialize;

use crate::model::{EPS_VS, Model, Solution, WINDOW};

#[derive(Debug, Clone, Serialize)]
pub struct ExactResult {
    pub status: String,
    pub time: f64,
    #[serde(flatten)]
    pub solution: Option<Solution>,
    /// Largest `|w_gs - T_g x_gs|` at the solution (model with transfers): 0 when the linearisation is exact.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linearization_gap: Option<f64>,
}

pub fn solve(model: &Model, target: f64, margin: f64, lambda: f64, time_limit: f64) -> ExactResult {
    let (lo, hi) = (target + margin, target + WINDOW - margin);
    let mut pb = RowProblem::default();
    let mut cols = Vec::with_capacity(model.n_groups());
    for g in 0..model.n_groups() {
        let mut gc = Vec::with_capacity(model.n_scen(g));
        for s in 0..model.n_scen(g) {
            let banned = model.priority.contains(&g) && model.sig[g][s] < model.sig_base[g] - EPS_VS;
            let ub = if banned { 0.0 } else { 1.0 };
            let cost = model.r[g][s] - lambda * model.l[g][s];
            gc.push(pb.add_integer_column(cost, 0.0..=ub));
        }
        cols.push(gc);
    }
    for gc in &cols {
        pb.add_row(1.0..=1.0, gc.iter().map(|&c| (c, 1.0)));
    }
    let lo_row = (0..model.n_groups()).flat_map(|g| {
        let gc = &cols[g];
        (0..model.n_scen(g)).map(move |s| (gc[s], 100.0 * model.a[g][s] - lo * model.r[g][s]))
    });
    pb.add_row(0.0.., lo_row);
    let hi_row = (0..model.n_groups()).flat_map(|g| {
        let gc = &cols[g];
        (0..model.n_scen(g)).map(move |s| (gc[s], 100.0 * model.a[g][s] - hi * model.r[g][s]))
    });
    pb.add_row(..=0.0, hi_row);

    let (status, time, found) = optimise(model, pb, time_limit);
    let solution = found.map(|(x, _)| model.describe(&x, target, margin));
    ExactResult { status, time, solution, linearization_gap: None }
}

/// Exact model with volume transfers as decision-dependent variables (see docs/METHODOLOGY.md).
///
/// Columns, in this order: `x_gs` (binary), `w_gs = T_g x_gs` and `T_g` (continuous), where `T_g` is the
/// volume group `g` receives from the other categories of its region, valued at the price of the scenario
/// chosen in `g`. Value share of priority groups is a linear row instead of a scenario filter.
pub fn solve_transfers(model: &Model, target: f64, margin: f64, time_limit: f64) -> ExactResult {
    let (lo, hi) = (target + margin, target + WINDOW - margin);
    let gn = model.n_groups();
    let tr = &model.transfers;
    let (mut lb, mut ub) = (vec![0.0; gn], vec![0.0; gn]);
    for (_, h, tau) in &tr.links {
        lb[*h] += tau.iter().copied().fold(f64::INFINITY, f64::min);
        ub[*h] += tau.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let price = |g: usize, s: usize| model.r[g][s] / model.v[g][s];
    let inc = |g: usize, s: usize| model.a[g][s] / model.v[g][s];

    let mut pb = RowProblem::default();
    let mut x = Vec::with_capacity(gn);
    for g in 0..gn {
        let mut gc = Vec::with_capacity(model.n_scen(g));
        for s in 0..model.n_scen(g) {
            gc.push(pb.add_integer_column(model.r[g][s] + tr.ext_revenue[g][s], 0.0..=1.0));
        }
        x.push(gc);
    }
    let mut w = Vec::with_capacity(gn);
    for g in 0..gn {
        let mut gc = Vec::with_capacity(model.n_scen(g));
        for s in 0..model.n_scen(g) {
            gc.push(pb.add_column(price(g, s), lb[g].min(0.0)..=ub[g].max(0.0)));
        }
        w.push(gc);
    }
    let mut t = Vec::with_capacity(gn);
    for g in 0..gn {
        t.push(pb.add_column(0.0, lb[g]..=ub[g]));
    }

    for gc in &x {
        pb.add_row(1.0..=1.0, gc.iter().map(|&c| (c, 1.0)));
    }
    // T_h = sum_g sum_s tau_gs,h x_gs
    let mut inflow: Vec<Vec<_>> = t.iter().map(|&c| vec![(c, -1.0)]).collect();
    for (g, h, tau) in &tr.links {
        inflow[*h].extend(x[*g].iter().zip(tau.iter()).map(|(&c, &v)| (c, v)));
    }
    for row in inflow {
        pb.add_row(0.0..=0.0, row);
    }
    for g in 0..gn {
        let (l, u) = (lb[g], ub[g]);
        for s in 0..model.n_scen(g) {
            let (xc, wc) = (x[g][s], w[g][s]);
            pb.add_row(..=0.0, [(wc, 1.0), (xc, -u)]); // w <= U x
            pb.add_row(0.0.., [(wc, 1.0), (xc, -l)]); // w >= L x
            pb.add_row(..=-l, [(wc, 1.0), (t[g], -1.0), (xc, -l)]); // w <= T - L (1 - x)
            pb.add_row(-u.., [(wc, 1.0), (t[g], -1.0), (xc, -u)]); // w >= T - U (1 - x)
        }
        // valid equality: exactly one scenario is chosen, so sum_s w_gs = T_g
        pb.add_row(0.0..=0.0, w[g].iter().map(|&c| (c, 1.0)).chain([(t[g], -1.0)]));
    }
    for &g in &model.priority {
        // (r + p T) / (m + p T) >= k  <=>  r - k m + (1 - k) p T >= 0
        let k = model.sig_base[g] - EPS_VS;
        let mut row = Vec::with_capacity(2 * model.n_scen(g));
        for s in 0..model.n_scen(g) {
            row.push((x[g][s], model.r[g][s] - k * model.m[g][s]));
            row.push((w[g][s], (1.0 - k) * price(g, s)));
        }
        pb.add_row(0.0.., row);
    }
    let (mut lo_row, mut hi_row) = (Vec::new(), Vec::new());
    for g in 0..gn {
        for s in 0..model.n_scen(g) {
            let (rx, ax, rw, aw) = (model.r[g][s] + tr.ext_revenue[g][s], model.a[g][s], price(g, s), inc(g, s));
            lo_row.push((x[g][s], 100.0 * ax - lo * rx));
            lo_row.push((w[g][s], 100.0 * aw - lo * rw));
            hi_row.push((x[g][s], 100.0 * ax - hi * rx));
            hi_row.push((w[g][s], 100.0 * aw - hi * rw));
        }
    }
    pb.add_row(0.0.., lo_row);
    pb.add_row(..=0.0, hi_row);

    let n = model.n_vars();
    let (status, time, found) = optimise(model, pb, time_limit);
    match found {
        None => ExactResult { status, time, solution: None, linearization_gap: None },
        Some((chosen, vals)) => {
            let mut gap: f64 = 0.0;
            let mut k = 0;
            for g in 0..gn {
                for _ in 0..model.n_scen(g) {
                    gap = gap.max((vals[n + k] - vals[2 * n + g] * vals[k]).abs());
                    k += 1;
                }
            }
            let solution = Some(model.describe_transfers(&chosen, target, margin));
            ExactResult { status, time, solution, linearization_gap: Some(gap) }
        }
    }
}

/// Solves a problem whose first columns are the `x_gs`, group by group. Returns the status, the solve time
/// and, if a solution was found, the chosen scenario of every group and the value of every column.
fn optimise(model: &Model, pb: RowProblem, time_limit: f64) -> (String, f64, Option<(Vec<usize>, Vec<f64>)>) {
    let mut m = pb.optimise(Sense::Maximise);
    m.make_quiet();
    m.set_option("mip_rel_gap", 1e-9);
    m.set_option("time_limit", time_limit);
    let t0 = Instant::now();
    let solved = m.solve();
    let time = t0.elapsed().as_secs_f64();
    let label = match solved.status() {
        HighsModelStatus::Optimal => "optimal",
        HighsModelStatus::ReachedTimeLimit => "time_limit",
        HighsModelStatus::Infeasible => return ("infeasible".into(), time, None),
        other => return (format!("{other:?}"), time, None),
    };
    let vals = solved.get_solution().columns().to_vec();
    if vals.is_empty() {
        return ("no_solution".into(), time, None);
    }
    let mut x = Vec::with_capacity(model.n_groups());
    let mut k = 0;
    for g in 0..model.n_groups() {
        let n = model.n_scen(g);
        x.push((0..n).max_by(|&i, &j| vals[k + i].partial_cmp(&vals[k + j]).unwrap()).unwrap());
        k += n;
    }
    (label.into(), time, Some((x, vals)))
}
