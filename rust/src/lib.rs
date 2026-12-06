//! Scenario-based price optimisation under a Weighted Price Increase (WPI) window.
//!
//! * [`data`]: load product-level scenarios and aggregate them per region-category group.
//! * [`exact`]: exact MILP (HiGHS) after linearising the WPI ratio window.
//! * [`memetic`]: memetic algorithm and the baseline genetic algorithm.
//! * [`montecarlo`]: robustness of a portfolio under demand uncertainty.

pub mod data;
pub mod exact;
pub mod memetic;
pub mod model;
pub mod montecarlo;
