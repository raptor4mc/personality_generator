//! Terminal and JSON rendering.

use std::fmt::Write as _;

use colored::Colorize;

use crate::coherence::Stage;
use crate::error::Result;
use crate::pipeline::{Inspection, Person, TraitRecord};
use crate::traits::Layer;

/// Width of a trait bar in cells.
pub const BAR_WIDTH: usize = 10;

/// Renders `value` in `[0, 1]` as a bar of `█` and `░`.
pub fn bar(value: f64, width: usize) -> String {
    let filled = ((value.clamp(0.0, 1.0) * width as f64).round() as usize).min(width);
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

fn colored_bar(value: f64) -> String {
    let b = bar(value, BAR_WIDTH);
    if value < 0.33 {
        b.blue().to_string()
    } else if value > 0.66 {
        b.red().to_string()
    } else {
        b
    }
}

/// `Introverted [███░░░░░░░] Extroverted 0.31`, plus before/after if smoothing altered it.
fn trait_line(r: &TraitRecord, name_w: usize, lw: usize, rw: usize) -> String {
    let mut s = format!(
        "  {:<name_w$}  {:>lw$} [{}] {:<rw$} {:.2}",
        r.name,
        r.left_pole,
        colored_bar(r.value),
        r.right_pole,
        r.value
    );
    if r.altered {
        let _ = write!(
            s,
            "  {}",
            format!("* smoothed {:.2} → {:.2}", r.raw, r.value).yellow()
        );
    }
    s
}

fn section(out: &mut String, p: &Person, layer: Layer) {
    let recs: Vec<&TraitRecord> = p.traits.iter().filter(|t| t.layer == layer).collect();
    if recs.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n{}",
        format!("━━ {} ({}) ━━", layer.title(), recs.len()).bold()
    );
    let (nw, lw, rw) = recs.iter().fold((0, 0, 0), |(n, l, r), t| {
        (
            n.max(t.name.chars().count()),
            l.max(t.left_pole.chars().count()),
            r.max(t.right_pole.chars().count()),
        )
    });
    let mut last_cat = "";
    for r in recs {
        if r.category != last_cat {
            let _ = writeln!(out, "{}", format!(" {}", r.category).cyan());
            last_cat = &r.category;
        }
        let _ = writeln!(out, "{}", trait_line(r, nw, lw, rw));
    }
}

/// Full human-readable report for one person.
pub fn render_person(p: &Person) -> String {
    let mut out = String::new();
    let mode = if p.smoothing_enabled {
        format!("coherence {:.2}", p.coherence_strength)
    } else {
        "smoothing OFF".to_owned()
    };
    let _ = writeln!(
        out,
        "{}",
        format!("═══ Person · seed {} · age {} · {mode} ═══", p.seed, p.age).bold()
    );
    let _ = writeln!(out, "\n{}\n{}", "Summary".bold(), p.summary.text);
    let _ = writeln!(
        out,
        "\n{} {}",
        "Archetypes:".bold(),
        p.summary.archetypes.join(" · ")
    );
    if let Some(c) = &p.worldview.compass {
        let _ = writeln!(
            out,
            "{} {} (economic {:+.2}, social {:+.2})",
            "Political compass:".bold(),
            c.label,
            c.x,
            c.y
        );
    }
    if let Some(r) = &p.worldview.relationship_style {
        let _ = writeln!(out, "{} {r}", "Relationship style:".bold());
    }
    let top: Vec<String> = p
        .ideology
        .iter()
        .take(3)
        .map(|c| format!("{} {:.2}", c.name, c.fit))
        .collect();
    let _ = writeln!(out, "{} {}", "Ideology fit:".bold(), top.join(" · "));

    for layer in [Layer::Base, Layer::Tier1, Layer::Tier2] {
        section(&mut out, p, layer);
    }
    // Worldview: show the label too.
    let _ = writeln!(
        out,
        "\n{}",
        format!("━━ {} ━━", Layer::Worldview.title()).bold()
    );
    let recs: Vec<&TraitRecord> = p
        .traits
        .iter()
        .filter(|t| t.layer == Layer::Worldview)
        .collect();
    let (nw, lw, rw) = recs.iter().fold((0, 0, 0), |(n, l, r), t| {
        (
            n.max(t.name.chars().count()),
            l.max(t.left_pole.chars().count()),
            r.max(t.right_pole.chars().count()),
        )
    });
    let mut last = "";
    for e in &p.worldview.entries {
        if e.group != last {
            let _ = writeln!(out, "{}", format!(" {}", e.group).cyan());
            last = &e.group;
        }
        if let Some(r) = recs.iter().find(|r| r.id == e.id) {
            let _ = writeln!(out, "{}  → {}", trait_line(r, nw, lw, rw), e.label.italic());
        }
    }
    section(&mut out, p, Layer::Mutation);

    let contradictions = p.contradictions();
    let _ = writeln!(out, "\n{}", "━━ Internal contradictions ━━".bold());
    if contradictions.is_empty() {
        let _ = writeln!(out, "  (none — remarkably consistent)");
    }
    for c in &contradictions {
        let _ = writeln!(
            out,
            "  [{} · {} · {:.2}] {}",
            c.id, c.kind, c.severity, c.explanation
        );
    }
    let altered = p.traits.iter().filter(|t| t.altered).count();
    if p.smoothing_enabled {
        let before: f64 = p.smoothing.iter().map(|r| r.tension_before).sum();
        let after: f64 = p.smoothing.iter().map(|r| r.tension_after).sum();
        let _ = writeln!(
            out,
            "\nSmoothing: {altered} trait(s) altered; total tension {before:.2} → {after:.2}"
        );
    }
    out
}

/// Side-by-side comparison of two people.
pub fn render_compare(a: &Person, b: &Person) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}",
        format!(
            "═══ Compare · seed {} (age {}) vs seed {} (age {}) ═══",
            a.seed, a.age, b.seed, b.age
        )
        .bold()
    );
    for (tag, p) in [("A", a), ("B", b)] {
        let compass = p
            .worldview
            .compass
            .as_ref()
            .map_or("n/a", |c| c.label.as_str());
        let _ = writeln!(
            out,
            "{tag}: {} | {}",
            compass,
            p.summary.archetypes.join(", ")
        );
    }
    let nw = a
        .traits
        .iter()
        .map(|t| t.name.chars().count())
        .max()
        .unwrap_or(10);
    for layer in [
        Layer::Base,
        Layer::Tier1,
        Layer::Tier2,
        Layer::Worldview,
        Layer::Mutation,
    ] {
        let _ = writeln!(out, "\n{}", format!("━━ {} ━━", layer.title()).bold());
        let mut names: Vec<&TraitRecord> = a.traits.iter().filter(|t| t.layer == layer).collect();
        for t in b.traits.iter().filter(|t| t.layer == layer) {
            if !names.iter().any(|x| x.id == t.id) {
                names.push(t);
            }
        }
        for t in names {
            let cell = |p: &Person| match p.get(&t.id) {
                Some(r) => format!("[{}] {:.2}", colored_bar(r.value), r.value),
                None => format!("[{}] {}", "·".repeat(BAR_WIDTH), " — "),
            };
            let delta = match (a.value(&t.id), b.value(&t.id)) {
                (Some(x), Some(y)) => format!("{:+.2}", y - x),
                _ => String::new(),
            };
            let _ = writeln!(
                out,
                "  {:<nw$} {:>14}  {}  |  {}  {}",
                t.name,
                format!("{}↔{}", short(&t.left_pole), short(&t.right_pole)),
                cell(a),
                cell(b),
                delta
            );
        }
    }
    out
}

fn short(s: &str) -> String {
    let w: String = s.chars().take(6).collect();
    w
}

/// Log of every smoothing adjustment, one line each.
pub fn render_explain(p: &Person) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}",
        format!("═══ Smoothing log · seed {} ═══", p.seed).bold()
    );
    if !p.smoothing_enabled {
        out.push_str("Smoothing was disabled; nothing was adjusted.\n");
        return out;
    }
    for r in &p.smoothing {
        let _ = writeln!(
            out,
            "\n{}",
            format!(
                "── stage: {} · tension {:.2} → {:.2} · {} iteration(s) ──",
                r.stage.label(),
                r.tension_before,
                r.tension_after,
                r.iterations
            )
            .bold()
        );
        if r.adjustments.is_empty() {
            out.push_str("  (no adjustments)\n");
        }
        for a in &r.adjustments {
            let verb = if a.to < a.from { "lowered" } else { "raised" };
            let tail = if a.rule_id.starts_with("CLUSTER") {
                String::new()
            } else {
                format!(" ({} step(s))", a.steps)
            };
            let _ = writeln!(
                out,
                "  Rule {} ({}): tension {:.2}, {} {} {:.2} -> {:.2}{}",
                a.rule_id, a.rule_description, a.tension, verb, a.trait_id, a.from, a.to, tail
            );
        }
        if r.stage == Stage::Final {
            for t in &p.tensions {
                let _ = writeln!(
                    out,
                    "  remaining: Rule {} tension {:.2} — {}",
                    t.id, t.severity, t.explanation
                );
            }
        }
    }
    out
}

/// Description of a trait for the `inspect` command.
pub fn render_inspect(i: &Inspection) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{}", format!("{} ({})", i.name, i.id).bold());
    let _ = writeln!(
        out,
        "  layer: {}   anchor: {:.2}",
        i.layer.title(),
        i.anchor
    );
    let _ = writeln!(out, "  0.0 = {}   1.0 = {}", i.left_pole, i.right_pole);
    if let Some(d) = &i.distribution {
        let _ = writeln!(out, "  sampled from: {d}");
    }
    if !i.loadings.is_empty() {
        let l: Vec<String> = i
            .loadings
            .iter()
            .map(|(f, x)| format!("{f} {x:+.2}"))
            .collect();
        let _ = writeln!(out, "  loads on: {}", l.join(", "));
    }
    if let Some(v) = i.person_value {
        let _ = writeln!(out, "  this person's value: {v:.2}");
    }
    if let Some(f) = &i.formula {
        let _ = writeln!(out, "  formula: {f}");
    }
    if let Some(u) = &i.unlock {
        let _ = writeln!(out, "  unlock condition: {u}");
    }
    if !i.inputs.is_empty() {
        let _ = writeln!(out, "\n  inputs:");
        for inp in &i.inputs {
            let dir = if inp.weight >= 0.0 {
                "direct "
            } else {
                "inverse"
            };
            let extra = match (inp.value, inp.contribution) {
                (Some(v), Some(c)) => format!("   value {v:.2} → contributes {c:.2}"),
                (None, Some(_)) => "   (absent for this person)".to_owned(),
                _ => String::new(),
            };
            let _ = writeln!(out, "    {:+.2} {dir}  {}{extra}", inp.weight, inp.id);
        }
    }
    if !i.feeds.is_empty() {
        let _ = writeln!(out, "\n  feeds into:");
        for (id, w) in &i.feeds {
            let _ = writeln!(out, "    {w:+.2}  {id}");
        }
    }
    if !i.rules.is_empty() {
        let _ = writeln!(out, "\n  constraint rules involving it:");
        for (id, d) in &i.rules {
            let _ = writeln!(out, "    {id}: {d}");
        }
    }
    out
}

/// Pretty JSON for one or more people.
pub fn render_json(people: &[Person]) -> Result<String> {
    Ok(match people {
        [one] => serde_json::to_string_pretty(one)?,
        many => serde_json::to_string_pretty(many)?,
    })
}
