//! Trait definitions and data-driven loading.
//!
//! Base and derived traits live in RON files (`data/base_traits.ron`,
//! `data/derived_traits.ron`) and are merged into one [`Schema`]. Adding a trait means
//! adding a line of data, not touching engine code.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::derive::topological_order;
use crate::error::{Error, Result};
use crate::expr::Expr;

/// One slot per trait in the schema; `None` means the trait does not exist for this person.
pub type Values = Vec<Option<f64>>;

/// Clamps to `[0, 1]`, mapping NaN to the neutral midpoint.
pub fn clamp01(x: f64) -> f64 {
    if x.is_nan() { 0.5 } else { x.clamp(0.0, 1.0) }
}

/// Which pipeline layer a trait belongs to. Ordering is pipeline order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Layer {
    /// Layer 0: randomly sampled.
    Base,
    /// Tier 1: psychological traits.
    Tier1,
    /// Tier 2: dark/light dynamics.
    Tier2,
    /// Tier 3: worldview.
    Worldview,
    /// Mutations / sub-traits.
    Mutation,
}

impl Layer {
    /// Human-readable section title.
    pub fn title(self) -> &'static str {
        match self {
            Layer::Base => "Base traits",
            Layer::Tier1 => "Tier 1 · psychological",
            Layer::Tier2 => "Tier 2 · dark/light dynamics",
            Layer::Worldview => "Tier 3 · worldview",
            Layer::Mutation => "Mutations & sub-traits",
        }
    }
}

/// Sampling distribution of a base trait.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DistSpec {
    /// Flat uniform on `[0, 1]`.
    Uniform,
    /// Beta distribution parameterised by mean and concentration (`alpha + beta`).
    Beta {
        /// Mean in `(0, 1)`.
        mean: f64,
        /// `alpha + beta`; larger means fewer extremes.
        concentration: f64,
    },
}

impl Default for DistSpec {
    fn default() -> Self {
        DistSpec::Beta {
            mean: 0.5,
            concentration: 4.0,
        }
    }
}

impl DistSpec {
    /// Theoretical mean.
    pub fn mean(&self) -> f64 {
        match self {
            DistSpec::Uniform => 0.5,
            DistSpec::Beta { mean, .. } => *mean,
        }
    }

    fn validate(&self, id: &str) -> Result<()> {
        if let DistSpec::Beta {
            mean,
            concentration,
        } = self
            && !(*mean > 0.0 && *mean < 1.0 && *concentration > 0.0 && concentration.is_finite())
        {
            return Err(Error::InvalidData {
                context: format!("distribution of `{id}`"),
                reason: "mean must be in (0, 1) and concentration > 0".to_owned(),
            });
        }
        Ok(())
    }
}

/// How the weighted input sum is mapped into `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Activation {
    /// Identity (clamped).
    Linear,
    /// Logistic curve centred on 0.5; higher steepness pushes values toward the poles.
    Sigmoid {
        /// Slope at the midpoint.
        steepness: f64,
    },
    /// Zero below `at`, then rescaled linearly: the trait "emerges only above X".
    Threshold {
        /// Emergence point in `[0, 1)`.
        at: f64,
    },
}

impl Default for Activation {
    fn default() -> Self {
        Activation::Sigmoid { steepness: 7.0 }
    }
}

impl Activation {
    /// Applies the activation to a pre-activation value (nominally in `[0, 1]`).
    pub fn apply(&self, x: f64) -> f64 {
        let y = match self {
            Activation::Linear => x,
            Activation::Sigmoid { steepness } => 1.0 / (1.0 + (-steepness * (x - 0.5)).exp()),
            Activation::Threshold { at } => {
                if x < *at {
                    0.0
                } else {
                    (x - at) / (1.0 - at).max(1e-9)
                }
            }
        };
        clamp01(y)
    }

    /// Short description for `inspect`.
    pub fn describe(&self) -> String {
        match self {
            Activation::Linear => "linear".to_owned(),
            Activation::Sigmoid { steepness } => format!("sigmoid (steepness {steepness})"),
            Activation::Threshold { at } => format!("threshold (emerges above {at})"),
        }
    }
}

/// One weighted input of a derived trait.
#[derive(Clone, Copy, Debug)]
pub struct Input {
    /// Schema index of the source trait.
    pub idx: usize,
    /// Weight; negative means inverse relationship.
    pub weight: f64,
}

/// Everything needed to compute a derived trait.
#[derive(Clone, Debug)]
pub struct DerivedSpec {
    /// Weighted inputs.
    pub inputs: Vec<Input>,
    /// Shift added to the normalised weighted average.
    pub bias: f64,
    /// Standard deviation of per-person Gaussian noise.
    pub noise: f64,
    /// Output mapping.
    pub activation: Activation,
    /// If present, the trait only exists when this holds.
    pub unlock: Option<Expr>,
    /// Source text of the unlock condition (for display).
    pub unlock_src: String,
}

/// Whether a trait is sampled or derived.
#[derive(Clone, Debug)]
pub enum TraitKind {
    /// Randomly sampled with the given distribution.
    Base {
        /// Distribution.
        dist: DistSpec,
        /// Coordinates in factor space: `(factor index, loading)`.
        loadings: Vec<(usize, f64)>,
        /// Standard deviation of the trait's unique part, `sqrt(1 - explained variance)`.
        resid_sd: f64,
    },
    /// Computed from other traits.
    Derived(DerivedSpec),
}

/// A trait definition (base or derived).
#[derive(Clone, Debug)]
pub struct TraitDef {
    /// Index in the schema.
    pub idx: usize,
    /// Stable identifier.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Display/grouping category.
    pub category: String,
    /// Pipeline layer.
    pub layer: Layer,
    /// Meaning of 0.0.
    pub left_pole: String,
    /// Meaning of 1.0.
    pub right_pole: String,
    /// How core/stable the trait is, in `[0, 1]`; high anchors resist smoothing.
    pub anchor: f64,
    /// Sampling or derivation recipe.
    pub kind: TraitKind,
    /// Optional five custom labels (strong-left .. strong-right).
    pub labels: Vec<String>,
}

impl TraitDef {
    /// True for derived traits.
    pub fn is_derived(&self) -> bool {
        matches!(self.kind, TraitKind::Derived(_))
    }

    /// The derivation spec, if derived.
    pub fn spec(&self) -> Option<&DerivedSpec> {
        match &self.kind {
            TraitKind::Derived(s) => Some(s),
            TraitKind::Base { .. } => None,
        }
    }
}

/// The latent "personality space" behind base-trait sampling.
///
/// Every base trait has coordinates (loadings) on a few latent factors. Two traits that sit
/// close together in that space correlate; no pair is ever listed. Factors themselves may
/// correlate (`phi`), which produces higher-order structure such as a general stability factor.
#[derive(Clone, Debug)]
pub struct LatentModel {
    /// Factor ids.
    pub factors: Vec<String>,
    /// Factor correlation matrix.
    pub phi: Vec<Vec<f64>>,
    chol: Vec<Vec<f64>>,
    tables: Vec<Vec<f64>>,
}

impl LatentModel {
    /// Turns independent standard normals into correlated factor scores (`L · eps`).
    pub fn mix(&self, eps: &[f64]) -> Vec<f64> {
        self.chol
            .iter()
            .map(|row| row.iter().zip(eps).map(|(l, e)| l * e).sum())
            .collect()
    }

    /// Maps a uniform `u` to the trait's marginal distribution (inverse CDF, tabulated).
    pub fn quantile(&self, trait_idx: usize, u: f64) -> f64 {
        let Some(table) = self.tables.get(trait_idx).filter(|t| t.len() > 1) else {
            return u;
        };
        let pos = u.clamp(0.0, 1.0) * (table.len() - 1) as f64;
        let k = (pos.floor() as usize).min(table.len() - 2);
        let frac = pos - k as f64;
        table[k] * (1.0 - frac) + table[k + 1] * frac
    }
}

// ---------------------------------------------------------------------------------------------
// RON file shapes
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BaseFile {
    #[serde(default)]
    factors: Vec<String>,
    /// `(factor, factor, r)`; omitted pairs are uncorrelated.
    #[serde(default)]
    factor_correlations: Vec<(String, String, f64)>,
    traits: Vec<RawBase>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBase {
    id: String,
    name: String,
    category: String,
    left_pole: String,
    right_pole: String,
    anchor: f64,
    #[serde(default)]
    dist: DistSpec,
    #[serde(default)]
    loadings: Vec<(String, f64)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DerivedFile {
    traits: Vec<RawDerived>,
}

fn default_noise() -> f64 {
    0.04
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDerived {
    id: String,
    name: String,
    category: String,
    layer: Layer,
    left_pole: String,
    right_pole: String,
    anchor: f64,
    inputs: Vec<(String, f64)>,
    #[serde(default)]
    bias: f64,
    #[serde(default = "default_noise")]
    noise: f64,
    #[serde(default)]
    activation: Activation,
    #[serde(default)]
    unlock: String,
    #[serde(default)]
    labels: Vec<String>,
}

/// Parses RON, mapping errors into [`Error::Parse`].
pub(crate) fn parse_ron<T: serde::de::DeserializeOwned>(file: &str, src: &str) -> Result<T> {
    ron::from_str(src).map_err(|e| Error::Parse {
        file: file.to_owned(),
        message: e.to_string(),
    })
}

fn check_unit(context: &str, what: &str, x: f64) -> Result<()> {
    if x.is_finite() && (0.0..=1.0).contains(&x) {
        Ok(())
    } else {
        Err(Error::InvalidData {
            context: context.to_owned(),
            reason: format!("{what} must be in [0, 1], got {x}"),
        })
    }
}

/// Lower-triangular Cholesky factor; rejects matrices that are not positive definite.
fn cholesky(m: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = m.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = m[i][i] - s;
                if d <= 1e-9 {
                    return Err(Error::InvalidData {
                        context: "factor_correlations".to_owned(),
                        reason: "matrix is not positive definite (contradictory correlations)"
                            .to_owned(),
                    });
                }
                l[i][j] = d.sqrt();
            } else {
                l[i][j] = (m[i][j] - s) / l[j][j];
            }
        }
    }
    Ok(l)
}

/// The complete, validated set of trait definitions.
#[derive(Clone, Debug)]
pub struct Schema {
    defs: Vec<TraitDef>,
    index: HashMap<String, usize>,
    latent: LatentModel,
    order: Vec<usize>,
}

impl Schema {
    /// Builds a schema from the contents of `base_traits.ron` and `derived_traits.ron`.
    ///
    /// Validates ids, ranges, references, layer ordering and acyclicity.
    pub fn from_ron_strs(base_src: &str, derived_src: &str) -> Result<Self> {
        let base: BaseFile = parse_ron("base_traits.ron", base_src)?;
        let derived: DerivedFile = parse_ron("derived_traits.ron", derived_src)?;

        let mut index = HashMap::new();
        let ids = base
            .traits
            .iter()
            .map(|t| &t.id)
            .chain(derived.traits.iter().map(|t| &t.id));
        for (i, id) in ids.enumerate() {
            if index.insert(id.clone(), i).is_some() {
                return Err(Error::DuplicateTrait(id.clone()));
            }
        }
        let resolve = |n: &str| index.get(n).copied();

        let factor_idx: HashMap<&str, usize> = base
            .factors
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i))
            .collect();
        if factor_idx.len() != base.factors.len() {
            return Err(Error::InvalidData {
                context: "factors".to_owned(),
                reason: "duplicate factor id".to_owned(),
            });
        }
        let nf = base.factors.len();
        let mut phi = vec![vec![0.0; nf]; nf];
        for (i, row) in phi.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        for (a, b, r) in &base.factor_correlations {
            let look = |n: &String| {
                factor_idx
                    .get(n.as_str())
                    .copied()
                    .ok_or_else(|| Error::UnknownTrait {
                        id: n.clone(),
                        context: "factor_correlations".to_owned(),
                    })
            };
            let (i, j) = (look(a)?, look(b)?);
            if i == j || !r.is_finite() || r.abs() >= 1.0 {
                return Err(Error::InvalidData {
                    context: format!("factor correlation {a}~{b}"),
                    reason: "needs two different factors and |r| < 1".to_owned(),
                });
            }
            phi[i][j] = *r;
            phi[j][i] = *r;
        }
        let chol = cholesky(&phi)?;

        let mut defs = Vec::with_capacity(index.len());
        for raw in &base.traits {
            let ctx = format!("base trait `{}`", raw.id);
            check_unit(&ctx, "anchor", raw.anchor)?;
            raw.dist.validate(&raw.id)?;
            let mut loadings = Vec::with_capacity(raw.loadings.len());
            for (f, l) in &raw.loadings {
                let k = factor_idx
                    .get(f.as_str())
                    .copied()
                    .ok_or_else(|| Error::UnknownTrait {
                        id: f.clone(),
                        context: format!("loadings of `{}`", raw.id),
                    })?;
                if !l.is_finite() || l.abs() > 1.0 {
                    return Err(Error::InvalidData {
                        context: ctx,
                        reason: format!("loading on `{f}` must be in [-1, 1]"),
                    });
                }
                loadings.push((k, *l));
            }
            // Variance explained by the factors: λᵀ Φ λ. The rest is the trait's unique part.
            let explained: f64 = loadings
                .iter()
                .flat_map(|&(i, li)| loadings.iter().map(move |&(j, lj)| (i, li, j, lj)))
                .map(|(i, li, j, lj)| li * lj * phi[i][j])
                .sum();
            if explained > 1.0 + 1e-9 {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: format!("loadings explain {explained:.2} > 1 of the variance"),
                });
            }
            defs.push(TraitDef {
                idx: defs.len(),
                id: raw.id.clone(),
                name: raw.name.clone(),
                category: raw.category.clone(),
                layer: Layer::Base,
                left_pole: raw.left_pole.clone(),
                right_pole: raw.right_pole.clone(),
                anchor: raw.anchor,
                kind: TraitKind::Base {
                    dist: raw.dist,
                    resid_sd: (1.0 - explained).max(0.0).sqrt(),
                    loadings,
                },
                labels: Vec::new(),
            });
        }
        for raw in &derived.traits {
            let ctx = format!("derived trait `{}`", raw.id);
            check_unit(&ctx, "anchor", raw.anchor)?;
            if raw.layer == Layer::Base {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: "derived traits cannot be in layer Base".to_owned(),
                });
            }
            if raw.inputs.is_empty() {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: "needs at least one input".to_owned(),
                });
            }
            if !raw.labels.is_empty() && raw.labels.len() != 5 {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: "labels must contain exactly five entries".to_owned(),
                });
            }
            let mut inputs = Vec::with_capacity(raw.inputs.len());
            for (name, weight) in &raw.inputs {
                let idx = resolve(name).ok_or_else(|| Error::UnknownTrait {
                    id: name.clone(),
                    context: format!("inputs of `{}`", raw.id),
                })?;
                if !weight.is_finite() || *weight == 0.0 {
                    return Err(Error::InvalidData {
                        context: ctx,
                        reason: format!("input `{name}` needs a finite, non-zero weight"),
                    });
                }
                inputs.push(Input {
                    idx,
                    weight: *weight,
                });
            }
            let unlock = if raw.unlock.trim().is_empty() {
                None
            } else {
                Some(Expr::parse(&raw.unlock, &resolve)?)
            };
            defs.push(TraitDef {
                idx: defs.len(),
                id: raw.id.clone(),
                name: raw.name.clone(),
                category: raw.category.clone(),
                layer: raw.layer,
                left_pole: raw.left_pole.clone(),
                right_pole: raw.right_pole.clone(),
                anchor: raw.anchor,
                kind: TraitKind::Derived(DerivedSpec {
                    inputs,
                    bias: raw.bias,
                    noise: raw.noise.max(0.0),
                    activation: raw.activation,
                    unlock,
                    unlock_src: raw.unlock.trim().to_owned(),
                }),
                labels: raw.labels.clone(),
            });
        }

        let mut tables = vec![Vec::new(); defs.len()];
        for def in &defs {
            if let TraitKind::Base { dist, .. } = &def.kind {
                tables[def.idx] = crate::sampling::quantile_table(dist)?;
            }
        }
        let latent = LatentModel {
            factors: base.factors.clone(),
            phi,
            chol,
            tables,
        };

        // Layer ordering: a trait may only depend on its own or earlier layers.
        for def in &defs {
            for dep in crate::derive::dependencies(def) {
                if let Some(d) = defs.get(dep)
                    && d.layer > def.layer
                {
                    return Err(Error::LayerOrder {
                        id: def.id.clone(),
                        layer: format!("{:?}", def.layer),
                        dep: d.id.clone(),
                        dep_layer: format!("{:?}", d.layer),
                    });
                }
            }
        }
        let order = topological_order(&defs)?;
        Ok(Self {
            defs,
            index,
            latent,
            order,
        })
    }

    /// All trait definitions, in schema order (base first).
    pub fn defs(&self) -> &[TraitDef] {
        &self.defs
    }

    /// Number of traits.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// True if the schema has no traits.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    /// Definition by index.
    pub fn get(&self, idx: usize) -> Option<&TraitDef> {
        self.defs.get(idx)
    }

    /// Index of a trait id.
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.index.get(id).copied()
    }

    /// Definition by id.
    pub fn by_id(&self, id: &str) -> Option<&TraitDef> {
        self.index_of(id).and_then(|i| self.defs.get(i))
    }

    /// Derived traits in a valid evaluation order (topological).
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// The latent factor model used to sample base traits.
    pub fn latent(&self) -> &LatentModel {
        &self.latent
    }

    /// Correlation between two base traits implied by their coordinates in factor space
    /// (the latent Gaussian correlation, before the marginal transform). `None` if either is
    /// not a base trait.
    pub fn implied_correlation(&self, a: usize, b: usize) -> Option<f64> {
        let load = |i: usize| match &self.defs.get(i)?.kind {
            TraitKind::Base {
                loadings, resid_sd, ..
            } => Some((loadings, *resid_sd)),
            TraitKind::Derived(_) => None,
        };
        let ((la, _), (lb, _)) = (load(a)?, load(b)?);
        let cov: f64 = la
            .iter()
            .flat_map(|&(i, x)| lb.iter().map(move |&(j, y)| x * y * self.latent.phi[i][j]))
            .sum();
        Some(if a == b { 1.0 } else { cov })
    }

    /// Derived traits that use `idx` as an input, with the weight they give it.
    pub fn dependents(&self, idx: usize) -> Vec<(usize, f64)> {
        self.defs
            .iter()
            .filter_map(|d| {
                d.spec().and_then(|s| {
                    s.inputs
                        .iter()
                        .find(|i| i.idx == idx)
                        .map(|i| (d.idx, i.weight))
                })
            })
            .collect()
    }
}
