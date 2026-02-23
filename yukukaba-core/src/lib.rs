pub mod models;
pub mod cards;
pub mod scoring;
pub mod solver;
pub mod engine;
pub mod bindings;
pub mod env;
pub mod heuristic;

use pyo3::prelude::*;
use crate::bindings::{RustRandomAgent, RustDFSAgent, RustGame, RustAgent};
use crate::env::YukukabaEnv;

#[pyfunction]
fn benchmark_random(seed: u64, num_games: usize) -> PyResult<Vec<i32>> {
    let mut game = RustGame::new(seed);
    let mut scores = Vec::new();
    for i in 0..num_games {
        let mut r1 = RustRandomAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3) };
        let mut r2 = RustRandomAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3 + 1) };
        let mut r3 = RustRandomAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3 + 2) };
        let mut agents: [&mut dyn RustAgent; 3] = [&mut r1, &mut r2, &mut r3];
        let results = game.run_benchmark(&mut agents);
        scores.extend(results.iter().map(|p| p.total_score));
    }
    Ok(scores)
}

#[pyfunction]
fn benchmark_dfs(seed: u64, num_games: usize) -> PyResult<Vec<i32>> {
    let mut game = RustGame::new(seed);
    let mut scores = Vec::new();
    for i in 0..num_games {
        let mut r1 = RustDFSAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3) };
        let mut r2 = RustDFSAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3 + 1) };
        let mut r3 = RustDFSAgent { rng: rand::SeedableRng::seed_from_u64(seed + i as u64 * 3 + 2) };
        let mut agents: [&mut dyn RustAgent; 3] = [&mut r1, &mut r2, &mut r3];
        let results = game.run_benchmark(&mut agents);
        scores.extend(results.iter().map(|p| p.total_score));
    }
    Ok(scores)
}

#[pymodule]
fn yukukaba_core(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(benchmark_random, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_dfs, m)?)?;
    m.add_class::<YukukabaEnv>()?;
    Ok(())
}
