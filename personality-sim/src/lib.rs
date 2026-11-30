//! # personality-sim
//!
//! A procedural personality simulator. Layer 0 is random; every later layer is derived from
//! earlier ones, and a *coherence pass* smooths contradictions between stages so the result is
//! internally consistent rather than random noise.
//!
//! ```
//! use personality_sim::{Engine, GenerateConfig};
//!
//! # fn main() -> personality_sim::Result<()> {
//! let engine = Engine::embedded()?;
//! let person = engine.generate(&GenerateConfig::new(42))?;
//! assert_eq!(person.seed, 42);
//! assert!(person.traits.iter().all(|t| (0.0..=1.0).contains(&t.value)));
//! # Ok(()) }
//! ```
//!
//! Modules follow the pipeline: [`sampling`] (layer 0), [`coherence`] (smoothing),
//! [`derive`] (the derivation DAG), [`worldview`], [`archetype`], and [`pipeline`] which
//! wires them together. All traits, rules and clusters are data (`data/*.ron`).

#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

pub mod archetype;
pub mod coherence;
pub mod derive;
pub mod error;
pub mod expr;
pub mod lifestage;
pub mod output;
pub mod pipeline;
pub mod sampling;
pub mod traits;
pub mod worldview;

pub use error::{Error, Result};
pub use pipeline::{Engine, GenerateConfig, Person};
