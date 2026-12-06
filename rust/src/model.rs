//! Problem data and the closed-form evaluation of a portfolio (one scenario per group).

use serde::Serialize;

/// Width of the WPI window, in percentage points.
pub const WINDOW: f64 = 1.0;
/// Maximum value-share loss allowed in priority groups.
pub const EPS_VS: f64 = 0.005;
/// Numerical tolerance used to call a solution feasible.
pub const TOL: f64 = 1e-9;

/// Scenario-level coefficients for every region-category group.
#[derive(Debug, Clone)]
pub struct Model {
    pub groups: Vec<(String, String)>,
    pub categories: Vec<String>,
    pub regions: Vec<String>,
    /// Revenue of scenario `s` in group `g`: `r[g][s]`.
    pub r: Vec<Vec<f64>>,
    /// Revenue-weighted relative price change (numerator of the WPI).
    pub a: Vec<Vec<f64>>,
    pub v: Vec<Vec<f64>>,
    /// Implied market size (revenue / value share).
    pub m: Vec<Vec<f64>>,
    pub sig: Vec<Vec<f64>>,
    /// Cannibalisation cost towards sibling categories.
    pub l: Vec<Vec<f64>>,
    pub x0: Vec<usize>,
    pub sig_base: Vec<f64>,
    pub r_base: Vec<f64>,
    pub priority: Vec<usize>,
    /// Value-share shortfall of each scenario (0 outside priority groups).
    pub shortfall: Vec<Vec<f64>>,
    pub transfers: Transfers,
}

/// Volume transfers (VTM) towards the other categories of the same region.
#[derive(Debug, Clone, Default)]
pub struct Transfers {
    /// `(g, h, tau)`: volume group `g` sends to the optimised group `h`, per scenario of `g`.
    pub links: Vec<(usize, usize, Vec<f64>)>,
    /// Volume sent to categories that are not optimised in the region, per group and scenario.
    pub ext_volume: Vec<Vec<f64>>,
    /// That volume valued at the category's mean base price where it is optimised.
    pub ext_revenue: Vec<Vec<f64>>,
}

impl Model {
    pub fn n_groups(&self) -> usize {
        self.groups.len()
    }

    pub fn n_scen(&self, g: usize) -> usize {
        self.r[g].len()
    }

    pub fn n_vars(&self) -> usize {
        self.r.iter().map(Vec::len).sum()
    }

    pub fn totals(&self, x: &[usize]) -> Totals {
        let mut t = Totals::default();
        for (g, &s) in x.iter().enumerate() {
            t.r += self.r[g][s];
            t.a += self.a[g][s];
            t.v += self.v[g][s];
            t.m += self.m[g][s];
            t.l += self.l[g][s];
            t.short += self.shortfall[g][s];
        }
        t
    }

    pub fn describe(&self, x: &[usize], target: f64, margin: f64) -> Solution {
        let t = self.totals(x);
        Solution {
            x: x.to_vec(),
            wpi: 100.0 * t.a / t.r,
            revenue: t.r,
            volume: t.v,
            value_share: t.r / t.m,
            cannibalisation: t.l,
            feasible: violation(t.r, t.a, t.short, target, 0.0) <= TOL,
            feasible_margin: violation(t.r, t.a, t.short, target, margin) <= TOL,
            transfers: None,
        }
    }

    /// Totals with volume transfers under demand factors `f` (all 1 = nominal). A transfer scales with the
    /// factor of the group that sends it and is valued at the price of the scenario chosen in the destination.
    pub fn transfer_totals(&self, x: &[usize], f: &[f64]) -> TransferTotals {
        let mut received = vec![0.0; self.n_groups()];
        for (g, h, tau) in &self.transfers.links {
            received[*h] += f[*g] * tau[x[*g]];
        }
        let mut t = TransferTotals::default();
        for (g, &s) in x.iter().enumerate() {
            let price = self.r[g][s] / self.v[g][s];
            let own = f[g] * self.r[g][s] + price * received[g];
            t.revenue += own + f[g] * self.transfers.ext_revenue[g][s];
            t.a += f[g] * self.a[g][s] + self.a[g][s] / self.v[g][s] * received[g];
            t.volume_to_optimised += received[g];
            t.volume_to_other += f[g] * self.transfers.ext_volume[g][s];
            t.value_to_optimised += price * received[g];
            t.value_to_other += f[g] * self.transfers.ext_revenue[g][s];
            // competitors' sales do not move
            t.value_share.push(own / (self.m[g][s] - self.r[g][s] + own));
        }
        t
    }

    /// [`Model::describe`] plus the same portfolio evaluated with volume transfers.
    pub fn describe_transfers(&self, x: &[usize], target: f64, margin: f64) -> Solution {
        let t = self.transfer_totals(x, &vec![1.0; self.n_groups()]);
        let short: f64 = self.priority.iter().map(|&g| (self.sig_base[g] - EPS_VS - t.value_share[g]).max(0.0)).sum();
        let mut sol = self.describe(x, target, margin);
        sol.transfers = Some(TransferSummary {
            revenue: t.revenue,
            wpi: 100.0 * t.a / t.revenue,
            volume_to_optimised: t.volume_to_optimised,
            volume_to_other: t.volume_to_other,
            value_to_optimised: t.value_to_optimised,
            value_to_other: t.value_to_other,
            feasible: violation(t.revenue, t.a, short, target, 0.0) <= TOL,
            feasible_margin: violation(t.revenue, t.a, short, target, margin) <= TOL,
        });
        sol
    }
}

/// Sums over the selected scenarios when volume transfers are included.
#[derive(Debug, Default, Clone)]
pub struct TransferTotals {
    pub revenue: f64,
    /// Numerator of the WPI.
    pub a: f64,
    pub volume_to_optimised: f64,
    pub volume_to_other: f64,
    pub value_to_optimised: f64,
    pub value_to_other: f64,
    /// Value share of every group, including the volume it receives.
    pub value_share: Vec<f64>,
}

/// Sums over the selected scenarios.
#[derive(Debug, Default, Clone, Copy)]
pub struct Totals {
    pub r: f64,
    pub a: f64,
    pub v: f64,
    pub m: f64,
    pub l: f64,
    pub short: f64,
}

/// Distance to the WPI window `[w + d, w + WINDOW - d]` plus the value-share shortfall.
#[inline]
pub fn violation(r: f64, a: f64, short: f64, w: f64, d: f64) -> f64 {
    let wpi = 100.0 * a / r;
    (w + d - wpi).max(0.0) + (wpi - (w + WINDOW - d)).max(0.0) + 100.0 * short
}

#[derive(Debug, Clone, Serialize)]
pub struct Solution {
    pub x: Vec<usize>,
    pub wpi: f64,
    pub revenue: f64,
    pub volume: f64,
    pub value_share: f64,
    pub cannibalisation: f64,
    pub feasible: bool,
    pub feasible_margin: bool,
    /// The same portfolio evaluated with volume transfers (only when solved with them).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfers: Option<TransferSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TransferSummary {
    pub revenue: f64,
    pub wpi: f64,
    pub volume_to_optimised: f64,
    pub volume_to_other: f64,
    pub value_to_optimised: f64,
    pub value_to_other: f64,
    pub feasible: bool,
    pub feasible_margin: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn violation_is_zero_inside_window() {
        // WPI = 3.5% sits inside [3, 4]
        assert_eq!(violation(100.0, 3.5, 0.0, 3.0, 0.0), 0.0);
        // ... but not inside [3.6, 3.4] when the margin is too wide
        assert!(violation(100.0, 3.5, 0.0, 3.0, 0.6) > 0.0);
    }

    #[test]
    fn violation_measures_distance() {
        let v = violation(100.0, 2.5, 0.0, 3.0, 0.0);
        assert!((v - 0.5).abs() < 1e-12);
        let v = violation(100.0, 4.2, 0.0, 3.0, 0.0);
        assert!((v - 0.2).abs() < 1e-12);
    }
}
