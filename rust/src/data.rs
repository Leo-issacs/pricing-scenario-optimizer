//! Load the two CSV files and build the scenario-level [`Model`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::model::{EPS_VS, Model, Transfers};

#[derive(Debug, Deserialize)]
struct ProductRow {
    region: String,
    category: String,
    scenario: usize,
    #[allow(dead_code)]
    product_id: String,
    base_price: f64,
    sim_price: f64,
    base_volume: f64,
    opt_volume: f64,
    base_value_share: f64,
    opt_value_share: f64,
}

#[derive(Debug, Default, Clone)]
struct ScenarioAgg {
    revenue: f64,
    volume: f64,
    a: f64,
    revenue_base: f64,
    volume_base: f64,
    sigma: Option<f64>,
    sigma_base: Option<f64>,
    change_max: f64,
}

type Key = (String, String, usize);

/// Linear-interpolation quantile (same convention as pandas' default).
pub fn quantile_linear(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = (v.len() - 1) as f64 * q;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

pub fn load(dir: &Path) -> Result<Model> {
    let products = dir.join("scenario_products.csv");
    let summary = dir.join("scenario_summary.csv");

    let mut agg: BTreeMap<Key, ScenarioAgg> = BTreeMap::new();
    let mut rdr = csv::Reader::from_path(&products).with_context(|| format!("reading {products:?}"))?;
    for row in rdr.deserialize() {
        let p: ProductRow = row?;
        ensure!(p.base_price > 0.0 && p.sim_price > 0.0 && p.base_volume > 0.0 && p.opt_volume > 0.0,
            "non-positive price or volume in {products:?}");
        let rev = p.sim_price * p.opt_volume;
        let change = p.sim_price / p.base_price - 1.0;
        let e = agg.entry((p.region, p.category, p.scenario)).or_insert_with(|| ScenarioAgg {
            change_max: f64::NEG_INFINITY,
            ..Default::default()
        });
        e.revenue += rev;
        e.volume += p.opt_volume;
        e.a += change * rev;
        e.revenue_base += p.base_price * p.base_volume;
        e.volume_base += p.base_volume;
        e.sigma.get_or_insert(p.opt_value_share);
        e.sigma_base.get_or_insert(p.base_value_share);
        e.change_max = e.change_max.max(change);
    }

    // VTM columns: vtm_<category>
    let mut rdr = csv::Reader::from_path(&summary).with_context(|| format!("reading {summary:?}"))?;
    let headers = rdr.headers()?.clone();
    let mut vtm: BTreeMap<Key, BTreeMap<String, f64>> = BTreeMap::new();
    for rec in rdr.records() {
        let rec = rec?;
        let key = (rec[0].to_string(), rec[1].to_string(), rec[2].parse::<usize>()?);
        let cols = headers.iter().zip(rec.iter()).skip(3)
            .map(|(h, v)| Ok((h.trim_start_matches("vtm_").to_uppercase(), v.parse::<f64>()?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        vtm.insert(key, cols);
    }

    let groups: Vec<(String, String)> = agg.keys().map(|(r, c, _)| (r.clone(), c.clone()))
        .collect::<BTreeSet<_>>().into_iter().collect();
    let categories: Vec<String> = groups.iter().map(|(_, c)| c.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let regions: Vec<String> = groups.iter().map(|(r, _)| r.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let (gn, k) = (groups.len(), categories.len());

    let (mut r, mut a, mut v, mut m, mut sig) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut x0, mut sig_base, mut r_base, mut unit_price) = (vec![], vec![], vec![], vec![]);
    let mut tau: Vec<Vec<Vec<f64>>> = vec![]; // tau[g][category][s]
    for (reg, cat) in &groups {
        let scen: Vec<(&usize, &ScenarioAgg)> = agg.range((reg.clone(), cat.clone(), 0)..=(reg.clone(), cat.clone(), usize::MAX))
            .map(|((_, _, s), e)| (s, e)).collect();
        for (i, (s, _)) in scen.iter().enumerate() {
            ensure!(**s == i, "scenarios of {reg}/{cat} are not consecutive from 0");
        }
        r.push(scen.iter().map(|(_, e)| e.revenue).collect::<Vec<_>>());
        v.push(scen.iter().map(|(_, e)| e.volume).collect::<Vec<_>>());
        a.push(scen.iter().map(|(_, e)| e.a).collect::<Vec<_>>());
        sig.push(scen.iter().map(|(_, e)| e.sigma.unwrap()).collect::<Vec<_>>());
        m.push(scen.iter().map(|(_, e)| e.revenue / e.sigma.unwrap()).collect::<Vec<_>>());
        // first scenario with the smallest maximum change (must be 0: the no-change scenario)
        let (base, min_change) = scen.iter().enumerate()
            .fold((0, f64::INFINITY), |(bi, bv), (i, (_, e))| if e.change_max < bv { (i, e.change_max) } else { (bi, bv) });
        if min_change != 0.0 {
            bail!("group {reg}/{cat} has no no-change scenario");
        }
        x0.push(base);
        sig_base.push(scen[0].1.sigma_base.unwrap());
        r_base.push(scen[base].1.revenue_base);
        unit_price.push(scen[base].1.revenue_base / scen[base].1.volume_base);
        let t = categories.iter().map(|c2| {
            (0..scen.len()).map(|s| vtm.get(&(reg.clone(), cat.clone(), s)).and_then(|row| row.get(c2)).copied().unwrap_or(0.0))
                .collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        tau.push(t);
    }

    // share of each category's transfers that goes to each other category
    let cat_idx = |c: &str| categories.iter().position(|x| x == c).unwrap();
    let mut kappa = vec![vec![0.0; k]; k];
    for g in 0..gn {
        let i = cat_idx(&groups[g].1);
        for j in 0..k {
            if j != i {
                kappa[i][j] += tau[g][j].iter().map(|x| x.abs()).sum::<f64>();
            }
        }
    }
    for row in kappa.iter_mut() {
        let tot: f64 = row.iter().sum();
        if tot > 0.0 {
            row.iter_mut().for_each(|x| *x /= tot);
        }
    }
    let cats_of = |reg: &str| groups.iter().filter(|(r_, _)| r_ == reg).map(|(_, c)| c.clone()).collect::<Vec<_>>();
    let region_of = |cat: &str| groups.iter().find(|(_, c)| c == cat).unwrap().0.clone();
    let mut rho = vec![vec![0.0; k]; k];
    for i in 0..k {
        let c = &categories[i];
        let sib: Vec<usize> = cats_of(&region_of(c)).iter().filter(|c2| *c2 != c).map(|c2| cat_idx(c2)).collect();
        if sib.is_empty() {
            continue;
        }
        let mean = sib.iter().map(|&j| kappa[i][j]).sum::<f64>() / sib.len() as f64;
        if mean > 0.0 {
            for &j in &sib {
                let ratio = kappa[i][j] / mean;
                rho[i][j] = if ratio >= 1.25 { 1.0 } else if ratio >= 0.75 { 0.5 } else { 0.25 };
            }
        }
    }
    let mut l = vec![];
    for g in 0..gn {
        let (reg, cat) = &groups[g];
        let i = cat_idx(cat);
        let costs = (0..r[g].len()).map(|s| {
            cats_of(reg).iter().filter(|c2| *c2 != cat).map(|c2| {
                let j = cat_idx(c2);
                let h = groups.iter().position(|(r_, c_)| r_ == reg && c_ == c2).unwrap();
                rho[i][j] * unit_price[h] * (-tau[g][j][s]).max(0.0)
            }).sum::<f64>()
        }).collect::<Vec<_>>();
        l.push(costs);
    }

    // volume transfers: to optimised groups of the same region, or to categories not optimised there,
    // valued at the category's mean base price where it is optimised
    let cat_price: Vec<f64> = categories.iter().map(|c| {
        let idx: Vec<usize> = (0..gn).filter(|&g| &groups[g].1 == c).collect();
        idx.iter().map(|&g| r_base[g]).sum::<f64>() / idx.iter().map(|&g| r_base[g] / unit_price[g]).sum::<f64>()
    }).collect();
    let mut transfers = Transfers::default();
    for g in 0..gn {
        let (reg, cat) = &groups[g];
        let n = r[g].len();
        let (mut ext_v, mut ext_r) = (vec![0.0; n], vec![0.0; n]);
        for (j, c2) in categories.iter().enumerate() {
            if c2 == cat || tau[g][j].iter().all(|&t| t == 0.0) {
                continue;
            }
            match groups.iter().position(|(r_, c_)| r_ == reg && c_ == c2) {
                Some(h) => transfers.links.push((g, h, tau[g][j].clone())),
                None => {
                    for s in 0..n {
                        ext_v[s] += tau[g][j][s];
                        ext_r[s] += cat_price[j] * tau[g][j][s];
                    }
                }
            }
        }
        transfers.ext_volume.push(ext_v);
        transfers.ext_revenue.push(ext_r);
    }

    let total_base: f64 = r_base.iter().sum();
    let pi: Vec<f64> = (0..gn).map(|g| (1.0 - sig_base[g]) * r_base[g] / total_base).collect();
    let cut = quantile_linear(&pi, 0.75);
    let priority: Vec<usize> = (0..gn).filter(|&g| pi[g] >= cut).collect();
    let shortfall = (0..gn).map(|g| {
        sig[g].iter().map(|&s| if priority.contains(&g) { (sig_base[g] - EPS_VS - s).max(0.0) } else { 0.0 }).collect()
    }).collect();

    Ok(Model { groups, categories, regions, r, a, v, m, sig, l, x0, sig_base, r_base, priority, shortfall, transfers })
}
