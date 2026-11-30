//! The generation pipeline (spec §1.5).
//!
//! ```text
//!  1 sample base          2 coherence(base)
//!  3 derive Tier 1        4 coherence(Tier 1)
//!  5 derive Tier 2        6 coherence(Tier 2)
//!  7 derive worldview     8 coherence(worldview: clusters + strict rules)
//!  9 life stage + mutations / sub-traits
//! 10 final coherence + remaining tensions
//! ```
//! Nothing derives from a layer that has not been smoothed first. Earlier layers are frozen
//! while a later one is smoothed; only the final pass may touch every layer.

use std::collections::BTreeMap;
use std::path::Path;

use rand::RngExt as _;
use serde::Serialize;

use crate::archetype::{ArchetypeSet, Contradiction, Summary, contradictions};
use crate::coherence::{
    ClusterScore, ClusterSet, ConstraintSet, SmoothConfig, SmoothCtx, SmoothReport, Stage, Tension,
    collect_tensions, smooth,
};
use crate::derive::{Contribution, contributions, evaluate_layer};
use crate::error::{Error, Result};
use crate::lifestage::LifeStage;
use crate::sampling::{sample_base, stream};
use crate::traits::{Layer, Schema, TraitKind, Values};
use crate::worldview::{Worldview, describe};

const BASE_RON: &str = include_str!("../data/base_traits.ron");
const DERIVED_RON: &str = include_str!("../data/derived_traits.ron");
const CONSTRAINTS_RON: &str = include_str!("../data/constraints.ron");
const CLUSTERS_RON: &str = include_str!("../data/ideology_clusters.ron");
const LIFE_STAGE_RON: &str = include_str!("../data/life_stage.ron");

/// Per-person generation settings.
#[derive(Clone, Debug)]
pub struct GenerateConfig {
    /// RNG seed; the same seed always yields the same person.
    pub seed: u64,
    /// Fixed age; if `None` it is drawn from the seed (18–80).
    pub age: Option<u32>,
    /// Smoothing tunables.
    pub smooth: SmoothConfig,
    /// Forced trait values (`--override trait=0.9`); pinned traits never move.
    pub overrides: BTreeMap<String, f64>,
    /// Record every smoothing adjustment (needed for `explain-smoothing`).
    pub log_adjustments: bool,
}

impl GenerateConfig {
    /// Default settings for a seed.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            age: None,
            smooth: SmoothConfig::default(),
            overrides: BTreeMap::new(),
            log_adjustments: false,
        }
    }

    /// Builder: force a trait value.
    #[must_use]
    pub fn with_override(mut self, id: &str, value: f64) -> Self {
        self.overrides.insert(id.to_owned(), value);
        self
    }

    /// Builder: disable the coherence pass.
    #[must_use]
    pub fn without_smoothing(mut self) -> Self {
        self.smooth.enabled = false;
        self
    }
}

/// A trait as it appears in the finished person.
#[derive(Clone, Debug, Serialize)]
pub struct TraitRecord {
    /// Trait id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Category.
    pub category: String,
    /// Layer.
    pub layer: Layer,
    /// Meaning of 0.0.
    pub left_pole: String,
    /// Meaning of 1.0.
    pub right_pole: String,
    /// Anchor.
    pub anchor: f64,
    /// Final value.
    pub value: f64,
    /// Value before any smoothing moved it.
    pub raw: f64,
    /// True if smoothing changed it.
    pub altered: bool,
}

/// A fully generated person.
#[derive(Clone, Debug, Serialize)]
pub struct Person {
    /// Seed.
    pub seed: u64,
    /// Age in years.
    pub age: u32,
    /// Whether smoothing was enabled.
    pub smoothing_enabled: bool,
    /// Global coherence strength used.
    pub coherence_strength: f64,
    /// Every trait that exists for this person, in schema order.
    pub traits: Vec<TraitRecord>,
    /// Labelled worldview and compass.
    pub worldview: Worldview,
    /// Ideology-cluster fits, best first.
    pub ideology: Vec<ClusterScore>,
    /// Summary, archetypes and flagged conflicts.
    pub summary: Summary,
    /// Remaining tensions (waived or unresolved coherence rules).
    pub tensions: Vec<Tension>,
    /// One report per coherence pass.
    pub smoothing: Vec<SmoothReport>,
}

impl Person {
    /// Looks a trait up by id.
    pub fn get(&self, id: &str) -> Option<&TraitRecord> {
        self.traits.iter().find(|t| t.id == id)
    }

    /// A trait's final value.
    pub fn value(&self, id: &str) -> Option<f64> {
        self.get(id).map(|t| t.value)
    }

    /// Tensions and extra flags merged into the "Internal contradictions" list.
    pub fn contradictions(&self) -> Vec<Contradiction> {
        contradictions(&self.tensions, &self.summary.flags)
    }
}

/// Output of the base layer (steps 1–2).
#[derive(Clone, Debug)]
pub struct BaseLayer {
    /// Values after sampling, correlation and overrides, before smoothing.
    pub raw: Values,
    /// Values after the base coherence pass.
    pub values: Values,
    /// Report for that pass.
    pub report: SmoothReport,
}

/// What `inspect` shows about a trait.
#[derive(Clone, Debug)]
pub struct Inspection {
    /// Trait id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Layer.
    pub layer: Layer,
    /// Left pole.
    pub left_pole: String,
    /// Right pole.
    pub right_pole: String,
    /// Anchor.
    pub anchor: f64,
    /// Distribution description for base traits.
    pub distribution: Option<String>,
    /// Inputs with weights (and, for a seeded person, values and contributions).
    pub inputs: Vec<InspectInput>,
    /// Coordinates in factor space for base traits: `(factor, loading)`.
    pub loadings: Vec<(String, f64)>,
    /// Bias, noise, activation (derived only).
    pub formula: Option<String>,
    /// Unlock condition source, if any.
    pub unlock: Option<String>,
    /// Derived traits that use this trait: `(id, weight)`.
    pub feeds: Vec<(String, f64)>,
    /// Constraint rules that mention this trait: `(id, description)`.
    pub rules: Vec<(String, String)>,
    /// The seeded person's value for the trait (`None` if absent or no seed given).
    pub person_value: Option<f64>,
}

/// One input row of an [`Inspection`].
#[derive(Clone, Debug)]
pub struct InspectInput {
    /// Input id.
    pub id: String,
    /// Weight.
    pub weight: f64,
    /// The person's value for it, when a seed was given.
    pub value: Option<f64>,
    /// Its share of the weighted average, when a seed was given.
    pub contribution: Option<f64>,
}

/// The loaded simulator: schema, rules, clusters and life-stage data.
#[derive(Clone, Debug)]
pub struct Engine {
    /// Trait schema.
    pub schema: Schema,
    /// Constraint rules.
    pub rules: ConstraintSet,
    /// Ideology clusters.
    pub clusters: ClusterSet,
    /// Life-stage modifiers.
    pub life_stage: LifeStage,
    archetypes: ArchetypeSet,
}

fn read(dir: &Path, name: &str) -> Result<String> {
    let path = dir.join(name);
    std::fs::read_to_string(&path).map_err(|source| Error::Io { path, source })
}

impl Engine {
    /// Loads the data files embedded in the binary.
    ///
    /// # Errors
    /// Only if the embedded data is invalid (a build-time bug).
    pub fn embedded() -> Result<Self> {
        Self::from_sources(
            BASE_RON,
            DERIVED_RON,
            CONSTRAINTS_RON,
            CLUSTERS_RON,
            LIFE_STAGE_RON,
        )
    }

    /// Loads the five RON files from a directory, so they can be edited without recompiling.
    ///
    /// # Errors
    /// I/O errors, parse errors, or validation errors (unknown ids, cycles, ...).
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_sources(
            &read(dir, "base_traits.ron")?,
            &read(dir, "derived_traits.ron")?,
            &read(dir, "constraints.ron")?,
            &read(dir, "ideology_clusters.ron")?,
            &read(dir, "life_stage.ron")?,
        )
    }

    /// Builds an engine from RON source strings.
    ///
    /// # Errors
    /// Parse or validation errors.
    pub fn from_sources(
        base: &str,
        derived: &str,
        constraints: &str,
        clusters: &str,
        life_stage: &str,
    ) -> Result<Self> {
        let schema = Schema::from_ron_strs(base, derived)?;
        let rules = ConstraintSet::from_ron_str(constraints, &schema)?;
        let clusters = ClusterSet::from_ron_str(clusters, &schema)?;
        let life_stage = LifeStage::from_ron_str(life_stage, &schema)?;
        let archetypes = ArchetypeSet::builtin(&schema)?;
        Ok(Self {
            schema,
            rules,
            clusters,
            life_stage,
            archetypes,
        })
    }

    fn pinned(&self, cfg: &GenerateConfig) -> Result<BTreeMap<usize, f64>> {
        let mut out = BTreeMap::new();
        for (id, v) in &cfg.overrides {
            let idx = self
                .schema
                .index_of(id)
                .ok_or_else(|| Error::UnknownTrait {
                    id: id.clone(),
                    context: "--override".to_owned(),
                })?;
            if !v.is_finite() || !(0.0..=1.0).contains(v) {
                return Err(Error::InvalidOverride(format!("{id}={v}")));
            }
            out.insert(idx, *v);
        }
        Ok(out)
    }

    fn pass(
        &self,
        stage: Stage,
        cfg: &GenerateConfig,
        pinned: &BTreeMap<usize, f64>,
        values: &mut Values,
    ) -> SmoothReport {
        let ctx = SmoothCtx {
            schema: &self.schema,
            rules: &self.rules,
            cfg: &cfg.smooth,
            seed: cfg.seed,
            stage,
            pinned,
        };
        let mut extra = Vec::new();
        if stage == Stage::Worldview && cfg.smooth.enabled {
            extra = self.clusters.smooth(&ctx, values, cfg.log_adjustments);
        }
        let mut report = smooth(&ctx, values, cfg.log_adjustments);
        if !extra.is_empty() {
            extra.append(&mut report.adjustments);
            report.adjustments = extra;
        }
        report
    }

    /// Steps 1–2 only: sample the base layer and smooth it. Cheap; used by statistical tests.
    ///
    /// # Errors
    /// Unknown/invalid overrides or invalid distributions.
    pub fn base_layer(&self, cfg: &GenerateConfig) -> Result<BaseLayer> {
        let pinned = self.pinned(cfg)?;
        let mut values = sample_base(&self.schema, cfg.seed)?;
        for (&i, &v) in &pinned {
            if self.schema.get(i).is_some_and(|d| d.layer == Layer::Base)
                && let Some(slot) = values.get_mut(i)
            {
                *slot = Some(v);
            }
        }
        let raw = values.clone();
        let report = self.pass(Stage::Base, cfg, &pinned, &mut values);
        Ok(BaseLayer {
            raw,
            values,
            report,
        })
    }

    /// Generates a complete person through all ten pipeline steps.
    ///
    /// # Errors
    /// Unknown/invalid overrides or invalid data.
    pub fn generate(&self, cfg: &GenerateConfig) -> Result<Person> {
        let pinned = self.pinned(cfg)?;
        let BaseLayer {
            mut raw,
            mut values,
            report,
        } = self.base_layer(cfg)?;
        let mut reports = vec![report];

        for (layer, stage) in [
            (Layer::Tier1, Stage::Tier1),
            (Layer::Tier2, Stage::Tier2),
            (Layer::Worldview, Stage::Worldview),
        ] {
            let created = evaluate_layer(&self.schema, layer, &mut values, cfg.seed, &pinned);
            for i in created {
                raw[i] = values[i];
            }
            reports.push(self.pass(stage, cfg, &pinned, &mut values));
        }

        // Step 9: life stage, then mutations / sub-traits.
        let age = cfg
            .age
            .unwrap_or_else(|| stream(cfg.seed, "age", "").random_range(18..=80));
        self.life_stage.apply(age, &mut values, &mut raw, &pinned);
        let created = evaluate_layer(
            &self.schema,
            Layer::Mutation,
            &mut values,
            cfg.seed,
            &pinned,
        );
        for i in created {
            raw[i] = values[i];
        }

        // Step 10: final pass over every layer, then report what is left.
        reports.push(self.pass(Stage::Final, cfg, &pinned, &mut values));
        let final_ctx = SmoothCtx {
            schema: &self.schema,
            rules: &self.rules,
            cfg: &cfg.smooth,
            seed: cfg.seed,
            stage: Stage::Final,
            pinned: &pinned,
        };
        let tensions = collect_tensions(&final_ctx, &values);

        let ideology = self.clusters.score_all(&values);
        let worldview = describe(&self.schema, &values, ideology.first());
        let summary =
            self.archetypes
                .summarise(&self.schema, &values, &worldview, &tensions, cfg.seed, age);
        let traits = self
            .schema
            .defs()
            .iter()
            .filter_map(|d| {
                let value = values.get(d.idx).copied().flatten()?;
                let r = raw.get(d.idx).copied().flatten().unwrap_or(value);
                Some(TraitRecord {
                    id: d.id.clone(),
                    name: d.name.clone(),
                    category: d.category.clone(),
                    layer: d.layer,
                    left_pole: d.left_pole.clone(),
                    right_pole: d.right_pole.clone(),
                    anchor: d.anchor,
                    value,
                    raw: r,
                    altered: (value - r).abs() >= 0.01,
                })
            })
            .collect();
        Ok(Person {
            seed: cfg.seed,
            age,
            smoothing_enabled: cfg.smooth.enabled,
            coherence_strength: cfg.smooth.strength,
            traits,
            worldview,
            ideology,
            summary,
            tensions,
            smoothing: reports,
        })
    }

    /// Describes a trait; with `person`, also shows that person's actual input values.
    ///
    /// # Errors
    /// [`Error::UnknownTrait`] for an unknown id.
    pub fn inspect(&self, id: &str, person: Option<&Person>) -> Result<Inspection> {
        let def = self.schema.by_id(id).ok_or_else(|| Error::UnknownTrait {
            id: id.to_owned(),
            context: "inspect".to_owned(),
        })?;
        let values: Values = self
            .schema
            .defs()
            .iter()
            .map(|d| person.and_then(|p| p.value(&d.id)))
            .collect();
        let name_of = |i: usize| self.schema.get(i).map(|d| d.id.clone()).unwrap_or_default();
        let (mut inputs, mut formula, mut unlock, mut distribution) =
            (Vec::new(), None, None, None);
        let mut factor_loadings: Vec<(String, f64)> = Vec::new();
        match &def.kind {
            TraitKind::Base { dist, loadings, .. } => {
                distribution = Some(format!("{dist:?}"));
                factor_loadings = loadings
                    .iter()
                    .filter_map(|&(k, l)| Some((self.schema.latent().factors.get(k)?.clone(), l)))
                    .collect();
            }
            TraitKind::Derived(spec) => {
                let contribs: Vec<Contribution> = contributions(spec, &values);
                inputs = contribs
                    .iter()
                    .map(|c| InspectInput {
                        id: name_of(c.idx),
                        weight: c.weight,
                        value: person.and(c.value),
                        contribution: person.map(|_| c.contribution),
                    })
                    .collect();
                formula = Some(format!(
                    "avg(|w|·x) + bias {:+.2}, noise σ={:.2}, {}",
                    spec.bias,
                    spec.noise,
                    spec.activation.describe()
                ));
                if !spec.unlock_src.is_empty() {
                    unlock = Some(spec.unlock_src.clone());
                }
            }
        }
        let feeds = self
            .schema
            .dependents(def.idx)
            .into_iter()
            .map(|(i, w)| (name_of(i), w))
            .collect();
        let rules = self
            .rules
            .rules
            .iter()
            .filter(|r| r.traits().contains(&def.idx))
            .map(|r| (r.id.clone(), r.description.clone()))
            .collect();
        Ok(Inspection {
            id: def.id.clone(),
            name: def.name.clone(),
            layer: def.layer,
            left_pole: def.left_pole.clone(),
            right_pole: def.right_pole.clone(),
            anchor: def.anchor,
            distribution,
            loadings: factor_loadings,
            inputs,
            formula,
            unlock,
            feeds,
            rules,
            person_value: person.and_then(|p| p.value(&def.id)),
        })
    }
}
