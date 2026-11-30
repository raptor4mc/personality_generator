//! Worldview presentation: labelled spectra, relationship style and the political compass.

use serde::Serialize;

use crate::coherence::ClusterScore;
use crate::traits::{Layer, Schema, TraitDef};

/// One worldview spectrum with a human-readable label.
#[derive(Clone, Debug, Serialize)]
pub struct WorldviewEntry {
    /// Trait id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Group: Political, Social, Philosophical or Life behavior.
    pub group: String,
    /// Value in `[0, 1]`.
    pub value: f64,
    /// Label such as "Leaning Authoritarian".
    pub label: String,
}

/// Political-compass style output.
#[derive(Clone, Debug, Serialize)]
pub struct Compass {
    /// Economic axis in `[-1, 1]` (negative = left, positive = right).
    pub x: f64,
    /// Social axis in `[-1, 1]` (negative = libertarian, positive = authoritarian).
    pub y: f64,
    /// Generated label, e.g. "Libertarian-leaning pragmatist".
    pub label: String,
}

/// The assembled worldview.
#[derive(Clone, Debug, Serialize)]
pub struct Worldview {
    /// All worldview spectra.
    pub entries: Vec<WorldviewEntry>,
    /// Compass coordinates and label, if the axes exist.
    pub compass: Option<Compass>,
    /// Attachment style derived from the two attachment dimensions.
    pub relationship_style: Option<String>,
    /// Best-fitting ideology cluster, if any.
    pub ideology: Option<String>,
}

/// Five-bucket label for a spectrum value: custom labels if the trait has them, otherwise
/// built from the pole names.
pub fn spectrum_label(def: &TraitDef, value: f64) -> String {
    let bucket = match value {
        v if v < 0.2 => 0,
        v if v < 0.4 => 1,
        v if v <= 0.6 => 2,
        v if v <= 0.8 => 3,
        _ => 4,
    };
    if let Some(l) = def.labels.get(bucket) {
        return l.clone();
    }
    match bucket {
        0 => format!("Strongly {}", def.left_pole),
        1 => format!("Leaning {}", def.left_pole),
        2 => format!("Balanced ({} / {})", def.left_pole, def.right_pole),
        3 => format!("Leaning {}", def.right_pole),
        _ => format!("Strongly {}", def.right_pole),
    }
}

fn get(schema: &Schema, v: &[Option<f64>], id: &str) -> Option<f64> {
    schema
        .index_of(id)
        .and_then(|i| v.get(i).copied().flatten())
}

/// Attachment style from anxiety and avoidance (each in `[0, 1]`).
pub fn attachment_style(anxiety: f64, avoidance: f64) -> &'static str {
    match (anxiety >= 0.5, avoidance >= 0.5) {
        (false, false) => "Secure",
        (true, false) => "Anxious (preoccupied)",
        (false, true) => "Avoidant (dismissive)",
        (true, true) => "Fearful-avoidant (disorganised)",
    }
}

/// Builds the compass label from the two axes plus temperament traits.
pub fn compass_label(schema: &Schema, v: &[Option<f64>], x: f64, y: f64) -> String {
    let (ax, ay) = (x.abs(), y.abs());
    let base = if ax < 0.12 && ay < 0.12 {
        "Centrist".to_owned()
    } else if ax > 2.0 * ay || ay > 2.0 * ax {
        let (mag, strong, mild) = if ax > ay {
            (
                ax,
                ("Strongly left", "Strongly right"),
                ("Left-leaning", "Right-leaning"),
            )
        } else {
            (
                ay,
                ("Strongly libertarian", "Strongly authoritarian"),
                ("Libertarian-leaning", "Authoritarian-leaning"),
            )
        };
        let positive = if ax > ay { x > 0.0 } else { y > 0.0 };
        let pair = if mag > 0.5 { strong } else { mild };
        (if positive { pair.1 } else { pair.0 }).to_owned()
    } else {
        let name = match (x < 0.0, y < 0.0) {
            (true, true) => "Libertarian left",
            (true, false) => "Authoritarian left",
            (false, true) => "Libertarian right",
            (false, false) => "Authoritarian right",
        };
        if ax.max(ay) < 0.35 {
            format!("{name}-leaning")
        } else {
            name.to_owned()
        }
    };
    let flex = get(schema, v, "cognitive_flexibility").unwrap_or(0.5);
    let abstract_t = get(schema, v, "abstract_thinking").unwrap_or(0.5);
    let materialist = get(schema, v, "materialist_outlook").unwrap_or(0.5);
    let change = get(schema, v, "change_orientation").unwrap_or(0.5);
    let intensity = ax.max(ay);
    let temperament = if change < 0.3 && intensity > 0.45 {
        "firebrand"
    } else if change > 0.72 {
        "traditionalist"
    } else if abstract_t > 0.6 && materialist < 0.45 {
        "idealist"
    } else if flex > 0.5 && intensity < 0.5 {
        "pragmatist"
    } else {
        "partisan"
    };
    format!("{base} {temperament}")
}

/// Builds the worldview from the person's values.
pub fn describe(
    schema: &Schema,
    v: &[Option<f64>],
    best_cluster: Option<&ClusterScore>,
) -> Worldview {
    let entries: Vec<WorldviewEntry> = schema
        .defs()
        .iter()
        .filter(|d| d.layer == Layer::Worldview)
        .filter_map(|d| {
            let value = v.get(d.idx).copied().flatten()?;
            Some(WorldviewEntry {
                id: d.id.clone(),
                name: d.name.clone(),
                group: d.category.clone(),
                value,
                label: spectrum_label(d, value),
            })
        })
        .collect();
    let compass = match (
        get(schema, v, "economic_axis"),
        get(schema, v, "social_axis"),
    ) {
        (Some(e), Some(s)) => {
            let (x, y) = ((e - 0.5) * 2.0, (s - 0.5) * 2.0);
            Some(Compass {
                x,
                y,
                label: compass_label(schema, v, x, y),
            })
        }
        _ => None,
    };
    let relationship_style = match (
        get(schema, v, "attachment_anxiety"),
        get(schema, v, "attachment_avoidance"),
    ) {
        (Some(a), Some(b)) => Some(attachment_style(a, b).to_owned()),
        _ => None,
    };
    Worldview {
        entries,
        compass,
        relationship_style,
        ideology: best_cluster.map(|c| c.name.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_quadrants() {
        assert_eq!(attachment_style(0.1, 0.1), "Secure");
        assert!(attachment_style(0.9, 0.1).starts_with("Anxious"));
        assert!(attachment_style(0.1, 0.9).starts_with("Avoidant"));
        assert!(attachment_style(0.9, 0.9).starts_with("Fearful"));
    }
}
