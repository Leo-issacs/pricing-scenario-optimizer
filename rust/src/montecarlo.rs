//! Robustness of a portfolio under demand uncertainty.
//!
//! Each replica multiplies the revenue of every group by a lognormal factor with mean 1:
//! one shared by all groups of a region (sigma 5%) times one specific to the group (sigma 3%).
//!
//! The factors have mean 1 and do not depend on the decision, and revenue is linear in them (with
//! transfers, each transfer scales with the factor of the group that sends it), so the expected revenue
//! equals the nominal revenue up to sampling noise. What the simulation adds is the probability of
//! staying inside the WPI window.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, LogNormal};
use serde::Serialize;

use crate::model::{Model, WINDOW};

/// `factors[n][g]`: demand factor of group `g` in replica `n`.
pub fn demand_factors(m: &Model, n: usize, seed: u64, sigma_region: f64, sigma_group: f64) -> Vec<Vec<f64>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let dr = LogNormal::new(-sigma_region * sigma_region / 2.0, sigma_region).unwrap();
    let dg = LogNormal::new(-sigma_group * sigma_group / 2.0, sigma_group).unwrap();
    let region_idx: Vec<usize> = m.groups.iter().map(|(r, _)| m.regions.iter().position(|x| x == r).unwrap()).collect();
    (0..n).map(|_| {
        let fr: Vec<f64> = (0..m.regions.len()).map(|_| dr.sample(&mut rng)).collect();
        region_idx.iter().map(|&ri| fr[ri] * dg.sample(&mut rng)).collect()
    }).collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct Robustness {
    pub expected_revenue: f64,
    pub ci95: [f64; 2],
    pub std: f64,
    pub p_window: f64,
    pub wpi_p5: f64,
    pub wpi_p95: f64,
}

pub fn simulate(m: &Model, x: &[usize], target: f64, factors: &[Vec<f64>]) -> Robustness {
    simulate_with(m, x, target, factors, false)
}

/// [`simulate`], optionally with volume transfers included in revenue and WPI.
pub fn simulate_with(m: &Model, x: &[usize], target: f64, factors: &[Vec<f64>], transfers: bool) -> Robustness {
    let n = factors.len() as f64;
    let (mut revs, mut wpis) = (Vec::with_capacity(factors.len()), Vec::with_capacity(factors.len()));
    for f in factors {
        let (mut r, mut a) = (0.0, 0.0);
        if transfers {
            let t = m.transfer_totals(x, f);
            (r, a) = (t.revenue, t.a);
        } else {
            for (g, &s) in x.iter().enumerate() {
                r += f[g] * m.r[g][s];
                a += f[g] * m.a[g][s];
            }
        }
        revs.push(r);
        wpis.push(100.0 * a / r);
    }
    let mean = revs.iter().sum::<f64>() / n;
    let std = (revs.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n).sqrt();
    let half = 1.96 * std / n.sqrt();
    let inside = wpis.iter().filter(|&&w| w >= target && w <= target + WINDOW).count() as f64;
    let mut sorted = wpis.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |q: f64| {
        let pos = (sorted.len() - 1) as f64 * q;
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(sorted.len() - 1);
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    };
    Robustness { expected_revenue: mean, ci95: [mean - half, mean + half], std, p_window: inside / n,
        wpi_p5: pct(0.05), wpi_p95: pct(0.95) }
}
