//! Life-stage modifiers: small age-dependent shifts (`data/life_stage.ron`).

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::traits::{Schema, Values, clamp01, parse_ron};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLifeStage {
    pivot_age: f64,
    max_shift: f64,
    /// `(trait, shift per decade away from the pivot age)`
    shifts: Vec<(String, f64)>,
}

/// Age-dependent trait shifts.
#[derive(Clone, Debug)]
pub struct LifeStage {
    pivot_age: f64,
    max_shift: f64,
    shifts: Vec<(usize, f64)>,
}

impl LifeStage {
    /// Parses `life_stage.ron`.
    pub fn from_ron_str(src: &str, schema: &Schema) -> Result<Self> {
        let raw: RawLifeStage = parse_ron("life_stage.ron", src)?;
        let mut shifts = Vec::new();
        for (id, per_decade) in raw.shifts {
            let idx = schema.index_of(&id).ok_or_else(|| Error::UnknownTrait {
                id: id.clone(),
                context: "life_stage.ron".to_owned(),
            })?;
            shifts.push((idx, per_decade));
        }
        Ok(Self {
            pivot_age: raw.pivot_age,
            max_shift: raw.max_shift.abs(),
            shifts,
        })
    }

    /// The shift applied to a trait with the given per-decade slope at `age`.
    pub fn shift(&self, age: u32, per_decade: f64) -> f64 {
        ((f64::from(age) - self.pivot_age) / 10.0 * per_decade)
            .clamp(-self.max_shift, self.max_shift)
    }

    /// Applies the shifts to `values` and `raw` alike (a life stage is not smoothing).
    pub fn apply(
        &self,
        age: u32,
        values: &mut Values,
        raw: &mut Values,
        pinned: &BTreeMap<usize, f64>,
    ) {
        for &(idx, per_decade) in &self.shifts {
            if pinned.contains_key(&idx) {
                continue;
            }
            let d = self.shift(age, per_decade);
            for vec in [&mut *values, &mut *raw] {
                if let Some(Some(v)) = vec.get_mut(idx) {
                    *v = clamp01(*v + d);
                }
            }
        }
    }
}
