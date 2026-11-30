//! Layer 0: sampling base traits from a latent factor model.
//!
//! Every trait draws from its own RNG stream, derived from `(seed, label, trait id)`.
//! Consequently a person's values are stable when traits are added, removed or reordered,
//! and unrelated stages (smoothing, waivers, noise) never perturb each other.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::error::{Error, Result};
use crate::traits::{DistSpec, Schema, TraitKind, Values, clamp01};

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A deterministic RNG stream for `(seed, label, id)`.
pub fn stream(seed: u64, label: &str, id: &str) -> ChaCha8Rng {
    let h = fnv1a(label) ^ fnv1a(id).rotate_left(21);
    ChaCha8Rng::seed_from_u64(splitmix64(seed ^ splitmix64(h)))
}

/// Cells used to integrate a Beta density when tabulating its inverse CDF.
const INTEGRATION_CELLS: usize = 16_384;
/// Points in a quantile table.
const TABLE_POINTS: usize = 1_025;

/// Tabulates the inverse CDF of `dist` at `TABLE_POINTS` evenly spaced probabilities.
///
/// The Beta CDF is integrated numerically (midpoint rule), which avoids needing special
/// functions and handles shape parameters below 1.
pub fn quantile_table(dist: &DistSpec) -> Result<Vec<f64>> {
    let steps = TABLE_POINTS - 1;
    let DistSpec::Beta {
        mean,
        concentration,
    } = dist
    else {
        return Ok((0..=steps).map(|k| k as f64 / steps as f64).collect());
    };
    let (a, b) = (mean * concentration, (1.0 - mean) * concentration);
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return Err(Error::InvalidData {
            context: "Beta distribution".to_owned(),
            reason: "alpha and beta must be positive".to_owned(),
        });
    }
    let n = INTEGRATION_CELLS;
    let mut cum = Vec::with_capacity(n);
    let mut total = 0.0;
    for j in 0..n {
        let x = (j as f64 + 0.5) / n as f64;
        total += ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln()).exp();
        cum.push(total);
    }
    for c in &mut cum {
        *c /= total;
    }
    let mut table = Vec::with_capacity(TABLE_POINTS);
    let mut j = 0;
    for k in 0..=steps {
        let u = k as f64 / steps as f64;
        while j + 1 < n && cum[j] < u {
            j += 1;
        }
        let lo = if j == 0 { 0.0 } else { cum[j - 1] };
        let width = (cum[j] - lo).max(1e-300);
        let x = (j as f64 + ((u - lo) / width).clamp(0.0, 1.0)) / n as f64;
        table.push(clamp01(x));
    }
    Ok(table)
}

/// Standard normal CDF (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7).
pub fn normal_cdf(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-z * z).exp();
    0.5 * (1.0 + erf.copysign(x))
}

/// Samples every base trait for `seed`.
///
/// A Gaussian copula: independent standard normals (one RNG stream per factor and per trait)
/// are mixed through the Cholesky factor of the factor-correlation matrix, combined with each
/// trait's loadings plus its unique noise, squashed to a uniform by the normal CDF, and finally
/// mapped through the trait's own inverse CDF. Marginals therefore stay Beta (or uniform) while
/// correlations come entirely from the traits' positions in factor space.
///
/// # Errors
/// Never in practice for a validated schema; the signature keeps room for data errors.
pub fn sample_base(schema: &Schema, seed: u64) -> Result<Values> {
    let latent = schema.latent();
    let eps: Vec<f64> = latent
        .factors
        .iter()
        .map(|f| StandardNormal.sample(&mut stream(seed, "factor", f)))
        .collect();
    let z = latent.mix(&eps);
    let mut values: Values = vec![None; schema.len()];
    for def in schema.defs() {
        if let TraitKind::Base {
            loadings, resid_sd, ..
        } = &def.kind
        {
            let unique: f64 = StandardNormal.sample(&mut stream(seed, "base", &def.id));
            let g: f64 = loadings.iter().map(|&(k, l)| l * z[k]).sum::<f64>() + resid_sd * unique;
            values[def.idx] = Some(clamp01(latent.quantile(def.idx, normal_cdf(g))));
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt as _;

    #[test]
    fn streams_are_deterministic_and_distinct() {
        let a: u64 = stream(1, "x", "a").random();
        let b: u64 = stream(1, "x", "a").random();
        let c: u64 = stream(1, "x", "b").random();
        let d: u64 = stream(2, "x", "a").random();
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }
}
