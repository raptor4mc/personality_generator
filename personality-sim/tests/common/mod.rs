//! Shared helpers for the integration tests.
#![allow(dead_code)]

use std::sync::OnceLock;

use personality_sim::{Engine, GenerateConfig, Person};

/// One engine for the whole test binary.
pub fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| Engine::embedded().expect("embedded data must load"))
}

pub fn person(seed: u64) -> Person {
    engine()
        .generate(&GenerateConfig::new(seed))
        .expect("generate")
}

pub fn person_with(cfg: &GenerateConfig) -> Person {
    engine().generate(cfg).expect("generate")
}

pub fn variance(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / n;
    xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n
}
