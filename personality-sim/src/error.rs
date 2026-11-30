//! Error type shared by the whole library.

use std::path::PathBuf;

use thiserror::Error;

/// Convenient result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while loading data or generating a person.
#[derive(Debug, Error)]
pub enum Error {
    /// A data file could not be read from disk.
    #[error("cannot read `{}`: {}", .path.display(), .source)]
    Io {
        /// Path that failed to load.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A data file is not valid RON (or does not match the expected shape).
    #[error("cannot parse `{file}`: {message}")]
    Parse {
        /// Logical name of the file.
        file: String,
        /// Parser message, including the line and column.
        message: String,
    },
    /// Two traits share the same id.
    #[error("duplicate trait id `{0}`")]
    DuplicateTrait(String),
    /// A trait id was referenced that does not exist.
    #[error("unknown trait `{id}` referenced in {context}")]
    UnknownTrait {
        /// The missing id.
        id: String,
        /// Where it was referenced.
        context: String,
    },
    /// The derived-trait graph contains a cycle.
    #[error("cycle in the derived-trait graph: {}", .0.join(" -> "))]
    Cycle(Vec<String>),
    /// A trait depends on a trait from a later layer.
    #[error(
        "trait `{id}` ({layer}) depends on `{dep}` which belongs to a later layer ({dep_layer})"
    )]
    LayerOrder {
        /// The offending trait.
        id: String,
        /// Its layer.
        layer: String,
        /// The dependency.
        dep: String,
        /// The dependency's layer.
        dep_layer: String,
    },
    /// An expression (constraint condition, unlock condition, ...) is malformed.
    #[error("invalid expression `{expr}`: {reason}")]
    Expression {
        /// The source text.
        expr: String,
        /// What is wrong with it.
        reason: String,
    },
    /// A data value is out of range or otherwise unusable.
    #[error("invalid data in {context}: {reason}")]
    InvalidData {
        /// Where the bad value lives.
        context: String,
        /// What is wrong.
        reason: String,
    },
    /// A `--override trait=value` argument is malformed.
    #[error("invalid override `{0}` (expected `trait=value` with value in [0, 1])")]
    InvalidOverride(String),
    /// JSON serialisation failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
