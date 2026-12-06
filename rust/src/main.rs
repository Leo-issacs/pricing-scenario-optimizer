use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use serde_json::json;

use pricing_opt::{data, exact, memetic, montecarlo};

#[derive(Parser)]
#[command(name = "pricing-opt", about = "Scenario-based price optimisation under a WPI window")]
struct Cli {
    /// Folder with scenario_products.csv and scenario_summary.csv
    #[arg(long, default_value = "data/synthetic", global = true)]
    data: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Solve the exact MILP for one WPI target
    Exact {
        #[arg(long)]
        target: f64,
        #[arg(long, default_value_t = 0.0)]
        margin: f64,
        /// Legacy: cannibalisation penalty weight from the course version; not recommended, use --transfers
        #[arg(long, default_value_t = 0.0)]
        lambda: f64,
        /// Volume transfers between categories as decision variables (exact McCormick linearisation)
        #[arg(long, conflicts_with = "lambda")]
        transfers: bool,
        #[arg(long, default_value_t = 60.0)]
        time_limit: f64,
    },
    /// Run the memetic algorithm (or the baseline GA with --baseline)
    Memetic {
        #[arg(long)]
        target: f64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 0.0)]
        margin: f64,
        #[arg(long)]
        baseline: bool,
        /// Default: 100 (memetic) or 50,000 (baseline)
        #[arg(long)]
        generations: Option<usize>,
    },
    /// Monte Carlo robustness of the exact solution (with margin) for one target
    Robustness {
        #[arg(long)]
        target: f64,
        #[arg(long, default_value_t = 0.06)]
        margin: f64,
        #[arg(long, default_value_t = 1000)]
        replicas: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        /// Solve and simulate the model with volume transfers
        #[arg(long)]
        transfers: bool,
    },
    /// Full report in the same layout as python/run_reference.py (used for cross-checking)
    Report {
        #[arg(long, default_value = "0,1,2,3,4,5,6,7")]
        targets: String,
        #[arg(long, default_value_t = 3)]
        seeds: u64,
        #[arg(long, default_value_t = 100)]
        generations: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();
    let model = data::load(&cli.data)?;
    let load_time = t0.elapsed().as_secs_f64();
    let out = match cli.cmd {
        Cmd::Exact { target, margin, lambda, transfers, time_limit } => {
            let r = if transfers {
                exact::solve_transfers(&model, target, margin, time_limit)
            } else {
                exact::solve(&model, target, margin, lambda, time_limit)
            };
            serde_json::to_value(r)?
        }
        Cmd::Memetic { target, seed, margin, baseline, generations } => {
            let gens = generations.unwrap_or(if baseline { 50_000 } else { 100 });
            let p = memetic::Params { target, margin, lambda: 0.0, memetic: !baseline, generations: gens };
            let t = Instant::now();
            let r = memetic::run(&model, p, seed);
            let time = t.elapsed().as_secs_f64();
            json!({"time": time, "evaluations": r.evaluations, "solution": model.describe(&r.x, target, margin)})
        }
        Cmd::Robustness { target, margin, replicas, seed, transfers } => {
            let ex = if transfers {
                exact::solve_transfers(&model, target, margin, 60.0)
            } else {
                exact::solve(&model, target, margin, 0.0, 60.0)
            };
            match &ex.solution {
                Some(sol) => {
                    let f = montecarlo::demand_factors(&model, replicas, seed, 0.05, 0.03);
                    json!({"exact": ex, "robustness": montecarlo::simulate_with(&model, &sol.x, target, &f, transfers)})
                }
                None => json!({"exact": ex}),
            }
        }
        Cmd::Report { targets, seeds, generations } => {
            let sums = |z: &Vec<Vec<f64>>| z.iter().flatten().sum::<f64>();
            let f = montecarlo::demand_factors(&model, 1000, 7, 0.05, 0.03);
            let (mut ex_rows, mut mem_rows, mut mc_rows, mut tr_rows) = (vec![], vec![], vec![], vec![]);
            for w in targets.split(',').map(|s| s.trim().parse::<f64>()) {
                let w = w?;
                for d in [0.0, 0.06] {
                    let r = exact::solve(&model, w, d, 0.0, 60.0);
                    if let (Some(sol), true) = (&r.solution, d > 0.0) {
                        mc_rows.push(json!({"target": w, "robustness": montecarlo::simulate(&model, &sol.x, w, &f)}));
                    }
                    ex_rows.push(json!({"target": w, "margin": d, "result": r}));
                    tr_rows.push(json!({"target": w, "margin": d, "result": exact::solve_transfers(&model, w, d, 60.0)}));
                }
                if w <= 5.0 {
                    for seed in 0..seeds {
                        let p = memetic::Params { target: w, margin: 0.0, lambda: 0.0, memetic: true, generations };
                        let t = Instant::now();
                        let r = memetic::run(&model, p, seed);
                        mem_rows.push(json!({"target": w, "seed": seed, "time": t.elapsed().as_secs_f64(),
                            "evaluations": r.evaluations, "solution": model.describe(&r.x, w, 0.0)}));
                    }
                }
                eprintln!("target {w} done");
            }
            json!({"load_time": load_time, "groups": model.groups, "x0": model.x0, "priority": model.priority,
                "n_scen": (0..model.n_groups()).map(|g| model.n_scen(g)).collect::<Vec<_>>(),
                "checksums": {"R": sums(&model.r), "A": sums(&model.a), "V": sums(&model.v), "M": sums(&model.m), "L": sums(&model.l)},
                "exact": ex_rows, "memetic": mem_rows, "montecarlo": mc_rows, "exact_transfers": tr_rows})
        }
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
