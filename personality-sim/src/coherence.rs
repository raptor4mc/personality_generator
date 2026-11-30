//! The coherence (smoothing) pass.
//!
//! Rules live in `data/constraints.ron`; ideology clusters in `data/ideology_clusters.ron`.
//!
//! **Algorithm (iterative relaxation).** For every rule whose traits exist, a *tension*
//! in `[0, 1]` is computed. For each violated rule the trait with the lowest anchor
//! (that may still move at this stage) yields and is pulled toward the compatible region by
//! `strength × tension × step`, scaled by `1 − 0.8·anchor` so that deep traits resist.
//! This repeats for a fixed number of iterations or until total tension is below a
//! tolerance. The lowest-tension state seen is kept, so smoothing never makes things worse.
//!
//! **Waivers.** A soft rule is waived for a person with a small probability (a pure function
//! of `(seed, rule id)`), producing a rare, flagged inner conflict. Hard rules never are.

use std::collections::{BTreeMap, HashMap};

use rand::RngExt as _;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::expr::{Atom, Cmp, Expr};
use crate::sampling::stream;
use crate::traits::{Layer, Schema, Values, clamp01, parse_ron};

/// Tension below this is not reported as a remaining contradiction.
pub const TENSION_FLOOR: f64 = 0.02;
/// Any violation above this is still pulled on, so values never hug a threshold from the wrong side.
const APPLY_FLOOR: f64 = 1e-6;
/// How far past the threshold a yielding trait is aimed.
const TARGET_MARGIN: f64 = 0.05;

fn val(v: &[Option<f64>], i: usize) -> Option<f64> {
    v.get(i).copied().flatten()
}

/// Fraction of a trait's step that survives its anchor: deep traits resist change.
pub fn resist(anchor: f64) -> f64 {
    1.0 - 0.8 * anchor.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------------------------

/// Whether a rule may ever be waived.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Hardness {
    /// Always resolved, never waived.
    Hard,
    /// Resolved, with a small chance of being waived.
    Soft,
}

/// Direction of a [`RuleKind::Correlation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Relation {
    /// The two traits should be close in value.
    Together,
    /// The two traits should be mirror images (`a ≈ 1 − b`).
    Opposed,
}

impl Relation {
    fn map(self, x: f64) -> f64 {
        match self {
            Relation::Together => x,
            Relation::Opposed => 1.0 - x,
        }
    }
}

fn default_tolerance() -> f64 {
    0.3
}

/// Rule kind as written in the data file.
#[derive(Clone, Debug, Deserialize)]
pub enum RawKind {
    /// `condition` describes a forbidden combination.
    Conflict,
    /// `condition` describes a state where a prerequisite is missing.
    Requires,
    /// A soft pull between two traits (optionally gated by `condition`).
    Correlation {
        /// First trait.
        a: String,
        /// Second trait.
        b: String,
        /// Together or opposed.
        relation: Relation,
        /// Gap allowed before tension starts.
        #[serde(default = "default_tolerance")]
        tolerance: f64,
    },
}

/// Which trait(s) yield, as written in the data file.
#[derive(Clone, Debug, Default, Deserialize)]
pub enum RawResolution {
    /// The lowest-anchor movable trait among the violating ones yields.
    #[default]
    Auto,
    /// The named traits yield.
    Yield(Vec<String>),
    /// Every violating trait yields (weighted by its anchor).
    Both,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRule {
    id: String,
    description: String,
    kind: RawKind,
    #[serde(default)]
    condition: String,
    strength: f64,
    hardness: Hardness,
    #[serde(default)]
    resolution: RawResolution,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRuleFile {
    rules: Vec<RawRule>,
}

/// Compiled rule kind.
#[derive(Clone, Debug)]
pub enum ConstraintKind {
    /// Forbidden combination.
    Conflict,
    /// Missing prerequisite.
    Requires,
    /// Soft pull between two traits.
    Correlation {
        /// First trait index.
        a: usize,
        /// Second trait index.
        b: usize,
        /// Together or opposed.
        relation: Relation,
        /// Allowed gap.
        tolerance: f64,
    },
}

/// Compiled resolution policy.
#[derive(Clone, Debug)]
pub enum Resolution {
    /// Lowest-anchor movable violating trait yields.
    Auto,
    /// These traits yield.
    Yield(Vec<usize>),
    /// All violating traits yield.
    Both,
}

/// A compiled constraint rule.
#[derive(Clone, Debug)]
pub struct Constraint {
    /// Stable id, e.g. `R012`.
    pub id: String,
    /// Human description.
    pub description: String,
    /// Kind.
    pub kind: ConstraintKind,
    /// Source text of the condition.
    pub condition_src: String,
    /// Compiled condition.
    pub condition: Expr,
    /// Enforcement strength in `[0, 1]`.
    pub strength: f64,
    /// Hard or soft.
    pub hardness: Hardness,
    /// Who yields.
    pub resolution: Resolution,
    atoms: Vec<Atom>,
    traits: Vec<usize>,
}

impl Constraint {
    /// Every trait the rule mentions.
    pub fn traits(&self) -> &[usize] {
        &self.traits
    }

    /// True if all traits the rule mentions currently exist.
    pub fn is_active(&self, v: &[Option<f64>]) -> bool {
        self.traits.iter().all(|&i| val(v, i).is_some())
    }

    /// Tension in `[0, 1]`: 0 = fine, 1 = maximum conflict.
    pub fn tension(&self, v: &[Option<f64>]) -> f64 {
        match &self.kind {
            ConstraintKind::Conflict | ConstraintKind::Requires => self.condition.degree(v),
            ConstraintKind::Correlation {
                a,
                b,
                relation,
                tolerance,
            } => {
                let (Some(x), Some(y)) = (val(v, *a), val(v, *b)) else {
                    return 0.0;
                };
                let gap = (x - relation.map(y)).abs();
                let raw = ((gap - tolerance) / (1.0 - tolerance).max(1e-9)).clamp(0.0, 1.0);
                raw * self.condition.degree(v)
            }
        }
    }

    /// Traits that could yield for this rule, ignoring current values.
    fn candidate_traits(&self) -> Vec<usize> {
        match &self.kind {
            ConstraintKind::Correlation { a, b, .. } => vec![*a, *b],
            _ => self.atoms.iter().map(|a| a.trait_idx).collect(),
        }
    }

    /// `trait=value` list for explanations.
    pub fn describe_values(&self, schema: &Schema, v: &[Option<f64>]) -> String {
        let mut parts = Vec::new();
        for &i in &self.traits {
            if let (Some(d), Some(x)) = (schema.get(i), val(v, i)) {
                parts.push(format!("{}={x:.2}", d.id));
            }
        }
        parts.join(", ")
    }
}

/// All compiled rules.
#[derive(Clone, Debug)]
pub struct ConstraintSet {
    /// Rules in file order.
    pub rules: Vec<Constraint>,
}

impl ConstraintSet {
    /// Parses and compiles `constraints.ron` against a schema.
    pub fn from_ron_str(src: &str, schema: &Schema) -> Result<Self> {
        let file: RawRuleFile = parse_ron("constraints.ron", src)?;
        let resolve = |n: &str| schema.index_of(n);
        let mut rules: Vec<Constraint> = Vec::with_capacity(file.rules.len());
        for raw in file.rules {
            let ctx = format!("rule `{}`", raw.id);
            if rules.iter().any(|r| r.id == raw.id) {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: "duplicate rule id".to_owned(),
                });
            }
            if !(0.0..=1.0).contains(&raw.strength) {
                return Err(Error::InvalidData {
                    context: ctx,
                    reason: "strength must be in [0, 1]".to_owned(),
                });
            }
            let (kind, condition, atoms, mut traits) = match &raw.kind {
                RawKind::Conflict | RawKind::Requires => {
                    if raw.condition.trim().is_empty() {
                        return Err(Error::InvalidData {
                            context: ctx,
                            reason: "Conflict/Requires rules need a condition".to_owned(),
                        });
                    }
                    let cond = Expr::parse(&raw.condition, &resolve)?;
                    let kind = if matches!(raw.kind, RawKind::Conflict) {
                        ConstraintKind::Conflict
                    } else {
                        ConstraintKind::Requires
                    };
                    let atoms = cond.atoms();
                    let traits = cond.traits();
                    (kind, cond, atoms, traits)
                }
                RawKind::Correlation {
                    a,
                    b,
                    relation,
                    tolerance,
                } => {
                    let look = |n: &str| {
                        resolve(n).ok_or_else(|| Error::UnknownTrait {
                            id: n.to_owned(),
                            context: ctx.clone(),
                        })
                    };
                    if !(0.0..1.0).contains(tolerance) {
                        return Err(Error::InvalidData {
                            context: ctx,
                            reason: "tolerance must be in [0, 1)".to_owned(),
                        });
                    }
                    let (ia, ib) = (look(a)?, look(b)?);
                    let cond = Expr::parse_or_always(&raw.condition, &resolve)?;
                    let mut traits = cond.traits();
                    traits.extend([ia, ib]);
                    (
                        ConstraintKind::Correlation {
                            a: ia,
                            b: ib,
                            relation: *relation,
                            tolerance: *tolerance,
                        },
                        cond,
                        Vec::new(),
                        traits,
                    )
                }
            };
            traits.sort_unstable();
            traits.dedup();
            let mut rule = Constraint {
                id: raw.id,
                description: raw.description,
                kind,
                condition_src: raw.condition,
                condition,
                strength: raw.strength,
                hardness: raw.hardness,
                resolution: Resolution::Auto,
                atoms,
                traits,
            };
            rule.resolution = match raw.resolution {
                RawResolution::Auto => Resolution::Auto,
                RawResolution::Both => Resolution::Both,
                RawResolution::Yield(names) => {
                    let cands = rule.candidate_traits();
                    let mut idxs = Vec::new();
                    for n in names {
                        let i = resolve(&n).ok_or_else(|| Error::UnknownTrait {
                            id: n.clone(),
                            context: format!("resolution of rule `{}`", rule.id),
                        })?;
                        if !cands.contains(&i) {
                            return Err(Error::InvalidData {
                                context: format!("rule `{}`", rule.id),
                                reason: format!("`{n}` cannot yield: it is not part of the rule"),
                            });
                        }
                        idxs.push(i);
                    }
                    Resolution::Yield(idxs)
                }
            };
            rules.push(rule);
        }
        Ok(Self { rules })
    }

    /// Looks a rule up by id.
    pub fn get(&self, id: &str) -> Option<&Constraint> {
        self.rules.iter().find(|r| r.id == id)
    }

    /// Ids of the rules waived for `seed` at the given waiver chance. Hard rules never appear.
    pub fn waived_ids(&self, seed: u64, chance: f64) -> Vec<&str> {
        self.rules
            .iter()
            .filter(|r| waiver_roll(r, seed, chance))
            .map(|r| r.id.as_str())
            .collect()
    }
}

/// Pure function of `(seed, rule)`: is this rule waived for this person?
pub fn waiver_roll(rule: &Constraint, seed: u64, chance: f64) -> bool {
    if rule.hardness == Hardness::Hard || !chance.is_finite() || chance <= 0.0 {
        return false;
    }
    stream(seed, "waive", &rule.id).random_bool(chance.min(1.0))
}

// ---------------------------------------------------------------------------------------------
// Configuration, stages, reports
// ---------------------------------------------------------------------------------------------

/// Tunables for the smoothing pass.
#[derive(Clone, Debug)]
pub struct SmoothConfig {
    /// Master switch (`--no-smooth` sets this to false).
    pub enabled: bool,
    /// Global coherence strength: 0.0 = chaos, 1.0 = strict.
    pub strength: f64,
    /// Maximum relaxation iterations per pass.
    pub iterations: usize,
    /// Base step size.
    pub step_size: f64,
    /// Stop when total (un-waived) tension falls below this.
    pub tolerance: f64,
    /// Probability that a soft rule is waived for a person.
    pub waiver_chance: f64,
    /// Strength of the ideology-cluster pull at the worldview stage.
    pub cluster_pull: f64,
}

impl Default for SmoothConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            strength: 1.0,
            iterations: 20,
            step_size: 0.15,
            tolerance: 0.002,
            waiver_chance: 0.03,
            cluster_pull: 0.35,
        }
    }
}

/// A pipeline stage at which a coherence pass runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage {
    /// After sampling base traits.
    Base,
    /// After deriving Tier 1.
    Tier1,
    /// After deriving Tier 2.
    Tier2,
    /// After deriving the worldview (strictest, cluster-based).
    Worldview,
    /// After mutations / life-stage modifiers.
    Final,
}

impl Stage {
    /// Whether traits of `layer` may be moved at this stage. Earlier layers are frozen.
    pub fn can_move(self, layer: Layer) -> bool {
        match self {
            Stage::Final => true,
            Stage::Base => layer == Layer::Base,
            Stage::Tier1 => layer == Layer::Tier1,
            Stage::Tier2 => layer == Layer::Tier2,
            Stage::Worldview => layer == Layer::Worldview,
        }
    }

    fn multiplier(self) -> f64 {
        if self == Stage::Worldview { 1.25 } else { 1.0 }
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            Stage::Base => "base traits",
            Stage::Tier1 => "tier 1",
            Stage::Tier2 => "tier 2",
            Stage::Worldview => "worldview",
            Stage::Final => "final",
        }
    }
}

/// One logged change made by smoothing (consecutive steps are merged).
#[derive(Clone, Debug, Serialize)]
pub struct Adjustment {
    /// Stage it happened in.
    pub stage: Stage,
    /// Rule id (or `CLUSTER:<id>`).
    pub rule_id: String,
    /// Rule description.
    pub rule_description: String,
    /// Tension when the rule first fired.
    pub tension: f64,
    /// Trait that moved.
    pub trait_id: String,
    /// Value before smoothing.
    pub from: f64,
    /// Value after smoothing.
    pub to: f64,
    /// Number of relaxation steps merged into this entry.
    pub steps: u32,
}

/// A contradiction that survived smoothing (waived or unresolved).
#[derive(Clone, Debug, Serialize)]
pub struct Tension {
    /// Rule id.
    pub id: String,
    /// Current tension in `[0, 1]`.
    pub severity: f64,
    /// Human-readable explanation with the trait values involved.
    pub explanation: String,
    /// True when the rule was waived (a deliberately kept rare combination).
    pub waived: bool,
}

/// Result of one coherence pass.
#[derive(Clone, Debug, Serialize)]
pub struct SmoothReport {
    /// Stage.
    pub stage: Stage,
    /// Total tension over all relevant rules before the pass.
    pub tension_before: f64,
    /// Total tension after the pass.
    pub tension_after: f64,
    /// Relaxation iterations actually run.
    pub iterations: usize,
    /// Logged adjustments (only when logging was requested).
    pub adjustments: Vec<Adjustment>,
}

/// Everything a pass needs.
pub struct SmoothCtx<'a> {
    /// Trait schema.
    pub schema: &'a Schema,
    /// Rules.
    pub rules: &'a ConstraintSet,
    /// Tunables.
    pub cfg: &'a SmoothConfig,
    /// Person seed (for waivers).
    pub seed: u64,
    /// Stage.
    pub stage: Stage,
    /// Pinned (overridden) traits, which never move.
    pub pinned: &'a BTreeMap<usize, f64>,
}

impl SmoothCtx<'_> {
    fn movable(&self, idx: usize) -> bool {
        self.schema
            .get(idx)
            .is_some_and(|d| self.stage.can_move(d.layer))
            && !self.pinned.contains_key(&idx)
    }

    fn anchor(&self, idx: usize) -> f64 {
        self.schema.get(idx).map_or(0.5, |d| d.anchor)
    }

    fn active_rules(&self, values: &[Option<f64>]) -> Vec<usize> {
        self.rules
            .rules
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                r.is_active(values) && r.candidate_traits().iter().any(|&i| self.movable(i))
            })
            .map(|(i, _)| i)
            .collect()
    }
}

#[derive(Default)]
struct AdjLog {
    entries: Vec<Adjustment>,
    index: HashMap<(usize, usize), usize>,
}

fn total_tension(active: &[usize], rules: &[Constraint], v: &[Option<f64>]) -> f64 {
    active.iter().map(|&i| rules[i].tension(v)).sum()
}

fn move_toward(x: f64, target: f64, amount: f64) -> f64 {
    clamp01(if x > target {
        (x - amount).max(target)
    } else {
        (x + amount).min(target)
    })
}

/// Runs one coherence pass in place.
pub fn smooth(ctx: &SmoothCtx<'_>, values: &mut Values, log: bool) -> SmoothReport {
    let rules = &ctx.rules.rules;
    let active = ctx.active_rules(values);
    let before = total_tension(&active, rules, values);
    let mut report = SmoothReport {
        stage: ctx.stage,
        tension_before: before,
        tension_after: before,
        iterations: 0,
        adjustments: Vec::new(),
    };
    if !ctx.cfg.enabled || ctx.cfg.strength <= 0.0 || active.is_empty() {
        return report;
    }

    let mut waived: Vec<Option<bool>> = vec![None; rules.len()];
    let mut is_waived = |ri: usize| -> bool {
        *waived[ri].get_or_insert_with(|| waiver_roll(&rules[ri], ctx.seed, ctx.cfg.waiver_chance))
    };
    let live_total = |values: &[Option<f64>], is_waived: &mut dyn FnMut(usize) -> bool| -> f64 {
        active
            .iter()
            .filter(|&&ri| !is_waived(ri))
            .map(|&ri| rules[ri].tension(values))
            .sum()
    };

    let mut adj = AdjLog::default();
    let mut best_live = live_total(values, &mut is_waived);
    let mut best = values.clone();
    for _ in 0..ctx.cfg.iterations {
        if best_live < ctx.cfg.tolerance {
            break;
        }
        report.iterations += 1;
        for &ri in &active {
            let rule = &rules[ri];
            let t = rule.tension(values);
            if t < APPLY_FLOOR || is_waived(ri) {
                continue;
            }
            apply_rule(ctx, ri, t, values, log.then_some(&mut adj));
        }
        let live = live_total(values, &mut is_waived);
        if live < best_live {
            best_live = live;
            best.clone_from(values);
        }
    }
    values.clone_from(&best);
    report.tension_after = total_tension(&active, rules, values);
    if log {
        for e in &mut adj.entries {
            if let Some(v) = ctx
                .schema
                .index_of(&e.trait_id)
                .and_then(|i| val(values, i))
            {
                e.to = v;
            }
        }
        adj.entries.retain(|e| (e.to - e.from).abs() > 1e-4);
        report.adjustments = adj.entries;
    }
    report
}

fn apply_rule(
    ctx: &SmoothCtx<'_>,
    ri: usize,
    tension: f64,
    values: &mut Values,
    mut log: Option<&mut AdjLog>,
) {
    let rule = &ctx.rules.rules[ri];
    let base_step = ctx.cfg.step_size
        * rule.strength
        * ctx.cfg.strength
        * ctx.stage.multiplier()
        * (0.3 + 0.7 * tension);

    // (trait, target) pairs to move toward.
    let mut moves: Vec<(usize, f64)> = Vec::new();
    match &rule.kind {
        ConstraintKind::Correlation {
            a,
            b,
            relation,
            tolerance,
        } => {
            let (Some(x), Some(y)) = (val(values, *a), val(values, *b)) else {
                return;
            };
            let candidates: Vec<usize> = [*a, *b].into_iter().filter(|&i| ctx.movable(i)).collect();
            let chosen = match &rule.resolution {
                Resolution::Yield(list) => candidates.into_iter().find(|i| list.contains(i)),
                _ => candidates
                    .into_iter()
                    .min_by(|&p, &q| ctx.anchor(p).total_cmp(&ctx.anchor(q))),
            };
            if let Some(i) = chosen {
                let (own, other) = if i == *a { (x, y) } else { (y, x) };
                let desired = relation.map(other);
                let target = if own > desired {
                    desired + tolerance * 0.5
                } else {
                    desired - tolerance * 0.5
                };
                moves.push((i, clamp01(target)));
            }
        }
        ConstraintKind::Conflict | ConstraintKind::Requires => {
            let mut violating: Vec<(Atom, f64)> = rule
                .atoms
                .iter()
                .filter(|a| ctx.movable(a.trait_idx))
                .filter_map(|a| {
                    let d = a.degree(val(values, a.trait_idx)?);
                    (d > 0.0).then_some((*a, d))
                })
                .collect();
            match &rule.resolution {
                Resolution::Auto => {
                    violating.sort_by(|p, q| {
                        ctx.anchor(p.0.trait_idx)
                            .total_cmp(&ctx.anchor(q.0.trait_idx))
                            .then(q.1.total_cmp(&p.1))
                    });
                    violating.truncate(1);
                }
                Resolution::Yield(list) => violating.retain(|(a, _)| list.contains(&a.trait_idx)),
                Resolution::Both => {}
            }
            for (a, _) in violating {
                let target = match a.cmp {
                    Cmp::Gt | Cmp::Ge => (a.threshold - TARGET_MARGIN).max(0.0),
                    Cmp::Lt | Cmp::Le => (a.threshold + TARGET_MARGIN).min(1.0),
                    Cmp::Eq | Cmp::Ne => continue,
                };
                moves.push((a.trait_idx, target));
            }
        }
    }

    for (idx, target) in moves {
        let Some(x) = val(values, idx) else { continue };
        let new = move_toward(x, target, base_step * resist(ctx.anchor(idx)));
        if (new - x).abs() < 1e-12 {
            continue;
        }
        if let Some(l) = log.as_deref_mut() {
            let trait_id = ctx
                .schema
                .get(idx)
                .map(|d| d.id.clone())
                .unwrap_or_default();
            let slot = *l.index.entry((ri, idx)).or_insert_with(|| {
                l.entries.push(Adjustment {
                    stage: ctx.stage,
                    rule_id: rule.id.clone(),
                    rule_description: rule.description.clone(),
                    tension,
                    trait_id,
                    from: x,
                    to: x,
                    steps: 0,
                });
                l.entries.len() - 1
            });
            if let Some(e) = l.entries.get_mut(slot) {
                e.to = new;
                e.steps += 1;
            }
        }
        if let Some(slot) = values.get_mut(idx) {
            *slot = Some(new);
        }
    }
}

/// Collects the contradictions that remain at the end: waived or unresolved rules.
pub fn collect_tensions(ctx: &SmoothCtx<'_>, values: &[Option<f64>]) -> Vec<Tension> {
    let mut out = Vec::new();
    for ri in ctx.active_rules(values) {
        let rule = &ctx.rules.rules[ri];
        let t = rule.tension(values);
        if t < TENSION_FLOOR {
            continue;
        }
        let waived = ctx.cfg.enabled && waiver_roll(rule, ctx.seed, ctx.cfg.waiver_chance);
        let why = if !ctx.cfg.enabled {
            "smoothing disabled"
        } else if waived {
            "waived: kept as a rare inner conflict"
        } else {
            "not fully resolved"
        };
        out.push(Tension {
            id: rule.id.clone(),
            severity: t,
            explanation: format!(
                "{} [{}] ({why})",
                rule.description,
                rule.describe_values(ctx.schema, values)
            ),
            waived,
        });
    }
    out.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    out
}

// ---------------------------------------------------------------------------------------------
// Ideology clusters
// ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCluster {
    id: String,
    name: String,
    description: String,
    /// `(trait, target, weight)`
    profile: Vec<(String, f64, f64)>,
    /// `(trait, band_low, band_high, weight)`
    #[serde(default)]
    incompatible: Vec<(String, f64, f64, f64)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawClusterFile {
    clusters: Vec<RawCluster>,
}

/// One entry of a cluster's compatible profile.
#[derive(Clone, Debug)]
pub struct ProfileEntry {
    /// Trait index.
    pub trait_idx: usize,
    /// Typical value for the cluster.
    pub target: f64,
    /// Importance.
    pub weight: f64,
}

/// A value band that is incompatible with the cluster.
#[derive(Clone, Debug)]
pub struct Incompatible {
    /// Trait index.
    pub trait_idx: usize,
    /// Lower bound of the band.
    pub lo: f64,
    /// Upper bound of the band.
    pub hi: f64,
    /// Penalty weight.
    pub weight: f64,
}

/// An ideology cluster: a coherent bundle of worldview traits.
#[derive(Clone, Debug)]
pub struct Cluster {
    /// Id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Compatible profile.
    pub profile: Vec<ProfileEntry>,
    /// Incompatible bands.
    pub incompatible: Vec<Incompatible>,
}

/// How well a person fits a cluster.
#[derive(Clone, Debug, Serialize)]
pub struct ClusterScore {
    /// Cluster id.
    pub id: String,
    /// Cluster name.
    pub name: String,
    /// Fit in `[0, 1]`.
    pub fit: f64,
}

impl Cluster {
    /// Fit in `[0, 1]`: weighted closeness to the profile minus penalties for incompatible bands.
    pub fn fit(&self, v: &[Option<f64>]) -> f64 {
        let (mut num, mut den) = (0.0, 0.0);
        for e in &self.profile {
            if let Some(x) = val(v, e.trait_idx) {
                num += e.weight * (1.0 - (x - e.target).abs());
                den += e.weight;
            }
        }
        if den <= 0.0 {
            return 0.0;
        }
        let mut penalty = 0.0;
        for inc in &self.incompatible {
            if let Some(x) = val(v, inc.trait_idx) {
                let dist = if x < inc.lo {
                    inc.lo - x
                } else if x > inc.hi {
                    x - inc.hi
                } else {
                    0.0
                };
                penalty += inc.weight * (1.0 - dist / 0.15).clamp(0.0, 1.0);
            }
        }
        (num / den - 0.12 * penalty).clamp(0.0, 1.0)
    }
}

/// All ideology clusters.
#[derive(Clone, Debug)]
pub struct ClusterSet {
    /// Clusters in file order.
    pub clusters: Vec<Cluster>,
}

/// Fit at or above which no cluster pull is applied.
const GOOD_FIT: f64 = 0.88;

impl ClusterSet {
    /// Parses `ideology_clusters.ron`.
    pub fn from_ron_str(src: &str, schema: &Schema) -> Result<Self> {
        let file: RawClusterFile = parse_ron("ideology_clusters.ron", src)?;
        let look = |n: &str, cluster: &str| {
            schema.index_of(n).ok_or_else(|| Error::UnknownTrait {
                id: n.to_owned(),
                context: format!("ideology cluster `{cluster}`"),
            })
        };
        let mut clusters = Vec::new();
        for raw in file.clusters {
            let mut profile = Vec::new();
            for (t, target, weight) in &raw.profile {
                if !(0.0..=1.0).contains(target) || *weight <= 0.0 {
                    return Err(Error::InvalidData {
                        context: format!("cluster `{}`", raw.id),
                        reason: format!("bad target/weight for `{t}`"),
                    });
                }
                profile.push(ProfileEntry {
                    trait_idx: look(t, &raw.id)?,
                    target: *target,
                    weight: *weight,
                });
            }
            let mut incompatible = Vec::new();
            for (t, lo, hi, weight) in &raw.incompatible {
                incompatible.push(Incompatible {
                    trait_idx: look(t, &raw.id)?,
                    lo: *lo,
                    hi: *hi,
                    weight: *weight,
                });
            }
            clusters.push(Cluster {
                id: raw.id,
                name: raw.name,
                description: raw.description,
                profile,
                incompatible,
            });
        }
        Ok(Self { clusters })
    }

    /// Scores a person against every cluster, best first.
    pub fn score_all(&self, v: &[Option<f64>]) -> Vec<ClusterScore> {
        let mut scores: Vec<ClusterScore> = self
            .clusters
            .iter()
            .map(|c| ClusterScore {
                id: c.id.clone(),
                name: c.name.clone(),
                fit: c.fit(v),
            })
            .collect();
        scores.sort_by(|a, b| b.fit.total_cmp(&a.fit));
        scores
    }

    /// Pulls worldview traits toward the best-fitting cluster, keeping individual variance.
    ///
    /// The pull is partial and fades to zero for a good fit, so overlapping hybrids
    /// (Christian socialism, liberation theology) survive while patchwork profiles are
    /// drawn toward a coherent ideology.
    pub fn smooth(&self, ctx: &SmoothCtx<'_>, values: &mut Values, log: bool) -> Vec<Adjustment> {
        let mut out = Vec::new();
        if !ctx.cfg.enabled || ctx.cfg.strength <= 0.0 {
            return out;
        }
        let scores = self.score_all(values);
        let Some(best) = scores.first() else {
            return out;
        };
        let Some(cluster) = self.clusters.iter().find(|c| c.id == best.id) else {
            return out;
        };
        let need = ((GOOD_FIT - best.fit) / 0.33).clamp(0.0, 1.0);
        let pull = ctx.cfg.cluster_pull * need * ctx.cfg.strength * ctx.stage.multiplier();
        let max_w = cluster
            .profile
            .iter()
            .map(|e| e.weight)
            .fold(f64::MIN_POSITIVE, f64::max);
        for e in &cluster.profile {
            if !ctx.movable(e.trait_idx) {
                continue;
            }
            let Some(x) = val(values, e.trait_idx) else {
                continue;
            };
            let new = clamp01(
                x + pull * resist(ctx.anchor(e.trait_idx)) * (e.weight / max_w) * (e.target - x),
            );
            if (new - x).abs() < 1e-4 {
                continue;
            }
            if log && (new - x).abs() >= 0.005 {
                out.push(Adjustment {
                    stage: ctx.stage,
                    rule_id: format!("CLUSTER:{}", cluster.id),
                    rule_description: format!("pulled toward ideology cluster “{}”", cluster.name),
                    tension: 1.0 - best.fit,
                    trait_id: ctx
                        .schema
                        .get(e.trait_idx)
                        .map(|d| d.id.clone())
                        .unwrap_or_default(),
                    from: x,
                    to: new,
                    steps: 1,
                });
            }
            if let Some(slot) = values.get_mut(e.trait_idx) {
                *slot = Some(new);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"(traits:[
        (id:"x",name:"X",category:"c",left_pole:"l",right_pole:"r",anchor:0.5),
        (id:"deep",name:"D",category:"c",left_pole:"l",right_pole:"r",anchor:0.95),
        (id:"shallow",name:"S",category:"c",left_pole:"l",right_pole:"r",anchor:0.1)])"#;
    const DERIVED: &str = "(traits:[])";

    fn rules_for(cond_trait: &str, resolution: &str) -> String {
        format!(
            r#"(rules:[(id:"T1",description:"t",kind:Conflict,
                condition:"x > 0.5 AND {cond_trait} > 0.5",strength:1.0,hardness:Soft,resolution:{resolution})])"#
        )
    }

    fn run(cond_trait: &str, resolution: &str) -> Values {
        let schema = Schema::from_ron_strs(BASE, DERIVED).unwrap();
        let set = ConstraintSet::from_ron_str(&rules_for(cond_trait, resolution), &schema).unwrap();
        let cfg = SmoothConfig {
            iterations: 1,
            waiver_chance: 0.0,
            ..SmoothConfig::default()
        };
        let pinned = BTreeMap::new();
        let ctx = SmoothCtx {
            schema: &schema,
            rules: &set,
            cfg: &cfg,
            seed: 1,
            stage: Stage::Base,
            pinned: &pinned,
        };
        let mut v: Values = vec![Some(0.9), Some(0.9), Some(0.9)];
        smooth(&ctx, &mut v, false);
        v
    }

    #[test]
    fn high_anchor_moves_less_than_low_anchor() {
        let deep = run("deep", "Yield([\"deep\"])");
        let shallow = run("shallow", "Yield([\"shallow\"])");
        let moved_deep = 0.9 - deep[1].unwrap();
        let moved_shallow = 0.9 - shallow[2].unwrap();
        assert!(moved_deep > 0.0 && moved_shallow > 0.0);
        assert!(
            moved_deep < moved_shallow * 0.6,
            "{moved_deep} vs {moved_shallow}"
        );
    }

    #[test]
    fn auto_picks_the_lowest_anchor() {
        let v = run("deep", "Auto");
        // `x` (anchor 0.5) is lower than `deep` (0.95), so x yields.
        assert!(v[0].unwrap() < 0.9);
        assert!((v[1].unwrap() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn frozen_layers_do_not_move_and_pinned_do_not_move() {
        let schema = Schema::from_ron_strs(BASE, DERIVED).unwrap();
        let set = ConstraintSet::from_ron_str(&rules_for("shallow", "Both"), &schema).unwrap();
        let cfg = SmoothConfig::default();
        let pinned: BTreeMap<usize, f64> = [(0usize, 0.9)].into();
        let ctx = SmoothCtx {
            schema: &schema,
            rules: &set,
            cfg: &cfg,
            seed: 1,
            stage: Stage::Base,
            pinned: &pinned,
        };
        let mut v: Values = vec![Some(0.9), Some(0.5), Some(0.9)];
        smooth(&ctx, &mut v, false);
        assert_eq!(v[0], Some(0.9));
        assert!(v[2].unwrap() <= 0.5 + 1e-9);
        let tier_ctx = SmoothCtx {
            stage: Stage::Tier1,
            ..ctx
        };
        let mut v2: Values = vec![Some(0.9), Some(0.5), Some(0.9)];
        smooth(&tier_ctx, &mut v2, false);
        assert_eq!(v2, vec![Some(0.9), Some(0.5), Some(0.9)]);
    }

    #[test]
    fn hard_rules_are_never_waived() {
        let schema = Schema::from_ron_strs(BASE, DERIVED).unwrap();
        let src = r#"(rules:[(id:"H",description:"h",kind:Conflict,condition:"x > 0.5",strength:1.0,hardness:Hard)])"#;
        let set = ConstraintSet::from_ron_str(src, &schema).unwrap();
        assert!((0..1000).all(|s| set.waived_ids(s, 1.0).is_empty()));
    }
}
