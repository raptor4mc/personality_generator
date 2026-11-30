//! Archetype tags, the templated summary and extra flagged contradictions.

use serde::Serialize;

use crate::coherence::Tension;
use crate::error::Result;
use crate::expr::Expr;
use crate::traits::{Layer, Schema};
use crate::worldview::Worldview;

/// `(name, condition)` — first match wins nothing; all matches are reported.
const ARCHETYPES: &[(&str, &str)] = &[
    (
        "Charismatic narcissist",
        "narcissism > 0.55 AND charisma > 0.6",
    ),
    (
        "Fragile show-off",
        "has(fragile_ego) AND need_for_attention > 0.6",
    ),
    (
        "Anxious perfectionist",
        "anxiety_proneness > 0.6 AND perfectionism_neurosis > 0.6",
    ),
    (
        "Gentle idealist",
        "empathy > 0.65 AND imagination > 0.6 AND aggression < 0.4",
    ),
    (
        "Ruthless operator",
        "machiavellianism > 0.65 AND ambition > 0.6",
    ),
    (
        "Cold-blooded manipulator",
        "psychopathy_tendency > 0.55 AND manipulativeness > 0.5",
    ),
    ("Warm caretaker", "altruism > 0.7 AND social_warmth > 0.65"),
    (
        "Stoic survivor",
        "resilience > 0.7 AND emotional_expressiveness < 0.4",
    ),
    (
        "Restless adventurer",
        "novelty_seeking > 0.7 AND risk_tolerance > 0.65",
    ),
    (
        "Quiet intellectual",
        "intellectual_depth > 0.7 AND sociability < 0.4",
    ),
    (
        "Natural leader",
        "leadership_drive > 0.7 AND charisma > 0.6",
    ),
    ("Hothead", "temper > 0.7 AND self_control < 0.4"),
    (
        "Cautious guardian",
        "caution > 0.7 AND tradition_attachment > 0.6 AND loyalty > 0.6",
    ),
    (
        "Free spirit",
        "rebelliousness > 0.65 AND creativity > 0.6 AND conformity < 0.4",
    ),
    (
        "Zealous believer",
        "religiosity > 0.8 AND moral_absolutism > 0.65",
    ),
    (
        "Cynical skeptic",
        "cynicism > 0.7 AND analytical_thinking > 0.55",
    ),
    ("People-pleaser", "people_pleasing > 0.7"),
    (
        "Burnout candidate",
        "has(workaholism) AND anxiety_proneness > 0.55",
    ),
    (
        "Social butterfly",
        "sociability > 0.75 AND charisma > 0.6 AND need_for_crowds > 0.5",
    ),
    (
        "Wise elder-soul",
        "wisdom > 0.75 AND emotional_intelligence > 0.65",
    ),
];

/// `(id, explanation, condition)` — milder than the coherence rules; kept as inner conflicts.
const FLAGS: &[(&str, &str, &str)] = &[
    (
        "F01",
        "Very ambitious but poorly disciplined",
        "ambition > 0.75 AND self_discipline < 0.3",
    ),
    (
        "F02",
        "Craves closeness yet avoids intimacy",
        "need_for_belonging > 0.7 AND attachment_avoidance > 0.65",
    ),
    (
        "F03",
        "Outwardly confident, inwardly fragile",
        "self_confidence > 0.7 AND self_esteem_stability < 0.3",
    ),
    (
        "F04",
        "Deeply empathic but holds vindictive grudges",
        "empathy > 0.75 AND vindictiveness > 0.7",
    ),
    (
        "F05",
        "Craves novelty while clinging to tradition",
        "novelty_seeking > 0.7 AND tradition_attachment > 0.7",
    ),
    (
        "F06",
        "Anxious yet drawn to risk",
        "anxiety > 0.7 AND risk_tolerance > 0.75",
    ),
    (
        "F07",
        "Devout but rebellious",
        "religiosity > 0.75 AND rebelliousness > 0.75",
    ),
    (
        "F08",
        "Wants perfection but cannot keep order",
        "perfectionism_drive > 0.75 AND orderliness < 0.3",
    ),
    (
        "F09",
        "Cooperative by nature, combative in conflict",
        "cooperativeness > 0.7 AND conflict_style > 0.75",
    ),
    (
        "F10",
        "Prizes solitude but needs an audience",
        "sociability < 0.3 AND need_for_attention > 0.75",
    ),
];

/// A trait singled out as extreme.
#[derive(Clone, Debug, Serialize)]
pub struct Extreme {
    /// Trait id.
    pub id: String,
    /// Value.
    pub value: f64,
    /// Phrase such as "very extroverted".
    pub phrase: String,
}

/// Extra flagged conflict.
#[derive(Clone, Debug, Serialize)]
pub struct Flag {
    /// Flag id.
    pub id: String,
    /// Explanation.
    pub explanation: String,
}

/// One entry of the "Internal contradictions" list.
#[derive(Clone, Debug, Serialize)]
pub struct Contradiction {
    /// Rule or flag id.
    pub id: String,
    /// `waived`, `unresolved` or `flagged`.
    pub kind: String,
    /// Severity in `[0, 1]` (flags use a fixed 0.4).
    pub severity: f64,
    /// Explanation.
    pub explanation: String,
}

/// Narrative summary and tags.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    /// 3–6 sentence templated description.
    pub text: String,
    /// Detected archetype tags.
    pub archetypes: Vec<String>,
    /// Five most-positive deviations from 0.5.
    pub highest: Vec<Extreme>,
    /// Five most-negative deviations from 0.5.
    pub lowest: Vec<Extreme>,
    /// Extra flagged conflicts (beyond coherence tensions).
    pub flags: Vec<Flag>,
}

/// Compiled archetype and flag rules.
#[derive(Clone, Debug)]
pub struct ArchetypeSet {
    archetypes: Vec<(&'static str, Expr)>,
    flags: Vec<(&'static str, &'static str, Expr)>,
}

fn intensity(dev: f64) -> &'static str {
    match dev.abs() {
        d if d >= 0.4 => "extreme",
        d if d >= 0.3 => "strong",
        d if d >= 0.2 => "marked",
        _ => "mild",
    }
}

fn article(word: &str) -> &'static str {
    if word.starts_with(['a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U']) {
        "an"
    } else {
        "a"
    }
}

fn join(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [a] => a.clone(),
        [a, b] => format!("{a} and {b}"),
        [rest @ .., last] => format!("{}, and {last}", rest.join(", ")),
    }
}

impl ArchetypeSet {
    /// Compiles the built-in tables against a schema.
    pub fn builtin(schema: &Schema) -> Result<Self> {
        let resolve = |n: &str| schema.index_of(n);
        let mut archetypes = Vec::new();
        for (name, cond) in ARCHETYPES {
            archetypes.push((*name, Expr::parse(cond, &resolve)?));
        }
        let mut flags = Vec::new();
        for (id, text, cond) in FLAGS {
            flags.push((*id, *text, Expr::parse(cond, &resolve)?));
        }
        Ok(Self { archetypes, flags })
    }

    /// The (at most three) strongest archetype tags whose conditions hold.
    ///
    /// Correlated traits mean a well-adjusted person satisfies many rules at once, so tags are
    /// ranked by how deeply their condition is met (fuzzy degree) and only the top three kept.
    pub fn detect(&self, v: &[Option<f64>]) -> Vec<String> {
        let mut hits: Vec<(f64, &str)> = self
            .archetypes
            .iter()
            .filter(|(_, e)| e.holds(v))
            .map(|(n, e)| (e.degree(v), *n))
            .collect();
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut tags: Vec<String> = hits
            .into_iter()
            .take(3)
            .map(|(_, n)| n.to_owned())
            .collect();
        if tags.is_empty() {
            tags.push("Balanced everyperson".to_owned());
        }
        tags
    }

    /// Extra flagged conflicts that hold.
    pub fn flagged(&self, v: &[Option<f64>]) -> Vec<Flag> {
        self.flags
            .iter()
            .filter(|(_, _, e)| e.holds(v))
            .map(|(id, text, _)| Flag {
                id: (*id).to_owned(),
                explanation: (*text).to_owned(),
            })
            .collect()
    }

    /// Builds the summary from final values.
    pub fn summarise(
        &self,
        schema: &Schema,
        v: &[Option<f64>],
        worldview: &Worldview,
        tensions: &[Tension],
        seed: u64,
        age: u32,
    ) -> Summary {
        let mut devs: Vec<(usize, f64)> = schema
            .defs()
            .iter()
            .filter(|d| matches!(d.layer, Layer::Base | Layer::Tier1 | Layer::Tier2))
            .filter_map(|d| Some((d.idx, v.get(d.idx).copied().flatten()? - 0.5)))
            .collect();
        devs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let make = |&(idx, dev): &(usize, f64)| {
            schema.get(idx).map(|d| Extreme {
                id: d.id.clone(),
                value: dev + 0.5,
                phrase: format!(
                    "{} ({})",
                    (if dev >= 0.0 {
                        &d.right_pole
                    } else {
                        &d.left_pole
                    })
                    .to_lowercase(),
                    intensity(dev)
                ),
            })
        };
        let highest: Vec<Extreme> = devs.iter().take(5).filter_map(make).collect();
        let lowest: Vec<Extreme> = devs.iter().rev().take(5).filter_map(make).collect();
        let archetypes = self.detect(v);
        let flags = self.flagged(v);

        let high_phrases: Vec<String> = highest.iter().map(|e| e.phrase.clone()).collect();
        let low_phrases: Vec<String> = lowest.iter().map(|e| e.phrase.clone()).collect();
        let variant = seed % 2 == 0;
        let mut sentences = Vec::new();
        sentences.push(if variant {
            format!(
                "At {age}, this person is defined above all by: {}.",
                join(&high_phrases)
            )
        } else {
            format!(
                "A {age}-year-old, they stand out through: {}.",
                join(&high_phrases)
            )
        });
        sentences.push(if variant {
            format!("At the other end of the scale: {}.", join(&low_phrases))
        } else {
            format!(
                "By contrast, the opposite poles show in: {}.",
                join(&low_phrases)
            )
        });
        if let Some(c) = &worldview.compass {
            let label = c.label.to_lowercase();
            let mut s = format!("Politically they read as {} {label}", article(&label));
            if let Some(i) = &worldview.ideology {
                s.push_str(&format!(", closest to the “{i}” ideology"));
            }
            if let Some(r) = &worldview.relationship_style {
                s.push_str(&format!(
                    "; in relationships their style is {}",
                    r.to_lowercase()
                ));
            }
            s.push('.');
            sentences.push(s);
        }
        sentences.push(format!(
            "Overall the profile reads as: {}.",
            join(&archetypes)
        ));
        let n = tensions.len() + flags.len();
        sentences.push(if n == 0 {
            "Their inner life is unusually consistent.".to_owned()
        } else if let Some(f) = flags.first() {
            format!(
                "They carry {n} inner tension{}, notably: {}.",
                if n == 1 { "" } else { "s" },
                f.explanation.to_lowercase()
            )
        } else {
            format!(
                "They carry {n} inner tension{} between values that do not quite fit together.",
                if n == 1 { "" } else { "s" }
            )
        });
        Summary {
            text: sentences.join(" "),
            archetypes,
            highest,
            lowest,
            flags,
        }
    }
}

/// Merges coherence tensions and extra flags into one contradictions list.
pub fn contradictions(tensions: &[Tension], flags: &[Flag]) -> Vec<Contradiction> {
    let mut out: Vec<Contradiction> = tensions
        .iter()
        .map(|t| Contradiction {
            id: t.id.clone(),
            kind: if t.waived { "waived" } else { "unresolved" }.to_owned(),
            severity: t.severity,
            explanation: t.explanation.clone(),
        })
        .collect();
    out.extend(flags.iter().map(|f| Contradiction {
        id: f.id.clone(),
        kind: "flagged".to_owned(),
        severity: 0.4,
        explanation: f.explanation.clone(),
    }));
    out
}
