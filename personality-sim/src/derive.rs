//! The derivation DAG: topological ordering, cycle detection and evaluation.
//!
//! A derived trait is computed as
//! `activation( Σ|wᵢ|·xᵢ′ / Σ|wᵢ| + bias + noise )` where `xᵢ′ = xᵢ` for positive weights
//! and `1 − xᵢ` for negative ones. Missing (locked) inputs are skipped and the weights
//! renormalised. Noise is drawn from a per-trait RNG stream, so adding or removing other
//! traits never changes a person's existing noise.

use std::collections::{BTreeMap, VecDeque};

use rand::RngExt as _;
use rand_distr::{Distribution, Normal};

use crate::error::{Error, Result};
use crate::sampling::stream;
use crate::traits::{DerivedSpec, Layer, Schema, TraitDef, Values, clamp01};

/// Every trait a definition depends on (inputs and unlock-condition traits).
pub(crate) fn dependencies(def: &TraitDef) -> Vec<usize> {
    let Some(spec) = def.spec() else {
        return Vec::new();
    };
    let mut deps: Vec<usize> = spec.inputs.iter().map(|i| i.idx).collect();
    if let Some(unlock) = &spec.unlock {
        deps.extend(unlock.traits());
    }
    deps.sort_unstable();
    deps.dedup();
    deps
}

/// Kahn's algorithm over the derived traits. Returns schema indices in evaluation order.
///
/// # Errors
/// [`Error::Cycle`] naming the traits on a cycle if the graph is not acyclic.
pub fn topological_order(defs: &[TraitDef]) -> Result<Vec<usize>> {
    let n = defs.len();
    let deps: Vec<Vec<usize>> = defs.iter().map(dependencies).collect();
    let mut indegree = vec![0usize; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, ds) in deps.iter().enumerate() {
        for &d in ds {
            if defs.get(d).is_some_and(TraitDef::is_derived) {
                indegree[i] += 1;
                children[d].push(i);
            }
        }
    }
    let derived_count = defs.iter().filter(|d| d.is_derived()).count();
    let mut queue: VecDeque<usize> = (0..n)
        .filter(|&i| defs[i].is_derived() && indegree[i] == 0)
        .collect();
    let mut order = Vec::with_capacity(derived_count);
    while let Some(i) = queue.pop_front() {
        order.push(i);
        for &c in &children[i] {
            indegree[c] -= 1;
            if indegree[c] == 0 {
                queue.push_back(c);
            }
        }
    }
    if order.len() == derived_count {
        return Ok(order);
    }
    let remaining: Vec<bool> = (0..n)
        .map(|i| defs[i].is_derived() && !order.contains(&i))
        .collect();
    Err(Error::Cycle(find_cycle(defs, &deps, &remaining)))
}

fn find_cycle(defs: &[TraitDef], deps: &[Vec<usize>], remaining: &[bool]) -> Vec<String> {
    let name = |i: usize| defs.get(i).map(|d| d.id.clone()).unwrap_or_default();
    let Some(start) = remaining.iter().position(|&r| r) else {
        return Vec::new();
    };
    let mut path: Vec<usize> = Vec::new();
    let mut cur = start;
    loop {
        if let Some(pos) = path.iter().position(|&p| p == cur) {
            let mut cycle: Vec<String> = path[pos..].iter().map(|&i| name(i)).collect();
            cycle.push(name(cur));
            return cycle;
        }
        path.push(cur);
        match deps[cur].iter().find(|&&d| remaining[d]) {
            Some(&next) => cur = next,
            None => return path.iter().map(|&i| name(i)).collect(),
        }
    }
}

/// How much one input contributed to a derived value (for `inspect`).
#[derive(Clone, Debug)]
pub struct Contribution {
    /// Input trait index.
    pub idx: usize,
    /// Declared weight.
    pub weight: f64,
    /// The input's current value, if present.
    pub value: Option<f64>,
    /// Share of the normalised sum contributed by this input.
    pub contribution: f64,
}

/// Normalised weighted average of the present inputs, or `None` if there are none.
fn weighted_average(spec: &DerivedSpec, values: &[Option<f64>]) -> Option<f64> {
    let (mut acc, mut total) = (0.0, 0.0);
    for input in &spec.inputs {
        if let Some(x) = values.get(input.idx).copied().flatten() {
            let w = input.weight.abs();
            acc += w * if input.weight > 0.0 { x } else { 1.0 - x };
            total += w;
        }
    }
    (total > 0.0).then(|| acc / total)
}

/// Per-input breakdown of a derived trait for the given values.
pub fn contributions(spec: &DerivedSpec, values: &[Option<f64>]) -> Vec<Contribution> {
    let total: f64 = spec
        .inputs
        .iter()
        .filter(|i| values.get(i.idx).copied().flatten().is_some())
        .map(|i| i.weight.abs())
        .sum();
    spec.inputs
        .iter()
        .map(|i| {
            let value = values.get(i.idx).copied().flatten();
            let contribution = match value {
                Some(x) if total > 0.0 => {
                    i.weight.abs() * if i.weight > 0.0 { x } else { 1.0 - x } / total
                }
                _ => 0.0,
            };
            Contribution {
                idx: i.idx,
                weight: i.weight,
                value,
                contribution,
            }
        })
        .collect()
}

/// Evaluates one derived trait. Returns `None` when it is locked or has no inputs.
pub fn evaluate_trait(def: &TraitDef, values: &[Option<f64>], seed: u64) -> Option<f64> {
    let spec = def.spec()?;
    if let Some(unlock) = &spec.unlock
        && !unlock.holds(values)
    {
        return None;
    }
    let lin = weighted_average(spec, values)?;
    let mut v = lin + spec.bias;
    if spec.noise > 0.0
        && let Ok(normal) = Normal::new(0.0, spec.noise)
    {
        let mut rng = stream(seed, "noise", &def.id);
        v += normal.sample(&mut rng);
    }
    Some(clamp01(spec.activation.apply(v)))
}

/// Evaluates every derived trait of `layer` in topological order, writing into `values`.
///
/// Pinned (overridden) traits take their forced value instead of being computed.
/// Returns the indices that were created.
pub fn evaluate_layer(
    schema: &Schema,
    layer: Layer,
    values: &mut Values,
    seed: u64,
    pinned: &BTreeMap<usize, f64>,
) -> Vec<usize> {
    let mut created = Vec::new();
    for &idx in schema.order() {
        let Some(def) = schema.get(idx) else { continue };
        if def.layer != layer {
            continue;
        }
        let v = match pinned.get(&idx) {
            Some(forced) => Some(*forced),
            None => evaluate_trait(def, values, seed),
        };
        if let Some(slot) = values.get_mut(idx) {
            *slot = v;
        }
        if v.is_some() {
            created.push(idx);
        }
    }
    created
}

// Silences an unused-import lint when `RngExt` is only needed transitively.
#[allow(dead_code)]
fn _assert_rng_ext<R: rand::Rng>(rng: &mut R) -> f64 {
    rng.random::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"(traits:[
        (id:"a",name:"A",category:"c",left_pole:"l",right_pole:"r",anchor:0.5),
        (id:"b",name:"B",category:"c",left_pole:"l",right_pole:"r",anchor:0.5)])"#;

    fn derived(body: &str) -> String {
        format!("(traits:[{body}])")
    }

    #[test]
    fn detects_cycles() {
        let d = derived(
            r#"(id:"x",name:"X",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("y",1.0)]),
               (id:"y",name:"Y",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("x",1.0),("a",0.5)])"#,
        );
        match Schema::from_ron_strs(BASE, &d) {
            Err(Error::Cycle(path)) => {
                assert!(path.contains(&"x".to_owned()) && path.contains(&"y".to_owned()));
            }
            other => panic!("expected cycle error, got {other:?}"),
        }
    }

    #[test]
    fn detects_self_dependency_through_unlock() {
        let d = derived(
            r#"(id:"x",name:"X",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("a",1.0)],unlock:"x > 0.1")"#,
        );
        assert!(matches!(
            Schema::from_ron_strs(BASE, &d),
            Err(Error::Cycle(_))
        ));
    }

    #[test]
    fn rejects_unknown_inputs_and_layer_violations() {
        let d = derived(
            r#"(id:"x",name:"X",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("nope",1.0)])"#,
        );
        assert!(matches!(
            Schema::from_ron_strs(BASE, &d),
            Err(Error::UnknownTrait { .. })
        ));
        let d = derived(
            r#"(id:"x",name:"X",category:"c",layer:Tier2,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("a",1.0)]),
               (id:"y",name:"Y",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,inputs:[("x",1.0)])"#,
        );
        assert!(matches!(
            Schema::from_ron_strs(BASE, &d),
            Err(Error::LayerOrder { .. })
        ));
    }

    #[test]
    fn negative_weights_invert_and_locked_inputs_are_skipped() {
        let d = derived(
            r#"(id:"x",name:"X",category:"c",layer:Tier1,left_pole:"l",right_pole:"r",anchor:0.5,
                inputs:[("a",1.0),("b",-1.0)],noise:0.0,activation:Linear)"#,
        );
        let schema = Schema::from_ron_strs(BASE, &d).unwrap();
        let x = schema.by_id("x").unwrap();
        let v = evaluate_trait(x, &[Some(1.0), Some(0.0), None], 1).unwrap();
        assert!((v - 1.0).abs() < 1e-9);
        let v = evaluate_trait(x, &[Some(0.2), None, None], 1).unwrap();
        assert!((v - 0.2).abs() < 1e-9);
        assert!(evaluate_trait(x, &[None, None, None], 1).is_none());
    }
}
