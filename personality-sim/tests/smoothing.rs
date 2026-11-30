mod common;

use common::*;
use personality_sim::GenerateConfig;
use personality_sim::coherence::Hardness;

fn base(seed: u64, smooth: bool) -> personality_sim::pipeline::BaseLayer {
    let mut cfg = GenerateConfig::new(seed);
    cfg.smooth.enabled = smooth;
    engine().base_layer(&cfg).unwrap()
}

#[test]
fn base_values_stay_in_unit_interval_after_smoothing() {
    for seed in 0..2000 {
        assert!(
            base(seed, true)
                .values
                .iter()
                .flatten()
                .all(|v| (0.0..=1.0).contains(v))
        );
    }
}

#[test]
fn total_tension_after_smoothing_is_lower_than_before() {
    let (mut improved, mut with_tension, mut only_waived) = (0, 0, 0);
    for seed in 0..3000 {
        let r = base(seed, true).report;
        assert!(r.tension_after <= r.tension_before + 1e-12, "seed {seed}");
        if r.tension_before > 0.05 {
            with_tension += 1;
            if r.tension_after < r.tension_before {
                improved += 1;
            } else {
                // No progress is only legitimate if every violated rule was waived for this person.
                let raw = base(seed, false).values;
                let waived = engine().rules.waived_ids(seed, 0.03);
                for rule in engine().rules.rules.iter().filter(|r| r.is_active(&raw)) {
                    if rule.tension(&raw) >= 0.02 {
                        assert!(
                            waived.contains(&rule.id.as_str()),
                            "seed {seed}: {} not waived but unresolved",
                            rule.id
                        );
                    }
                }
                only_waived += 1;
            }
        }
    }
    assert!(
        with_tension > 100,
        "tests need violating samples, got {with_tension}"
    );
    assert_eq!(improved + only_waived, with_tension);
    assert!(improved as f64 > 0.95 * with_tension as f64);
}

#[test]
fn whole_pipeline_never_ends_more_tense_than_it_started() {
    for seed in 0..500 {
        let p = person(seed);
        for r in &p.smoothing {
            assert!(
                r.tension_after <= r.tension_before + 1e-12,
                "seed {seed} stage {:?}",
                r.stage
            );
        }
    }
}

#[test]
fn extreme_religious_communist_combos_vanish_after_smoothing() {
    // Correlated sampling makes devout communists rare to begin with, so use many seeds.
    let n = 50_000u64;
    let idx = |id: &str| engine().schema.index_of(id).unwrap();
    let (rel, left) = (idx("religiosity"), idx("economic_left_radicalism"));
    let count = |smooth: bool| {
        (0..n)
            .filter(|&s| {
                let v = base(s, smooth).values;
                v[rel].unwrap() > 0.75 && v[left].unwrap() > 0.75
            })
            .count()
    };
    let (raw, smoothed) = (count(false), count(true));
    // Whatever remains must be waived rare cases (~3% of the raw count, with slack).
    let allowed = (raw as f64 * 0.03 * 3.0).ceil() as usize + 2;
    assert!(
        raw >= 25,
        "need enough raw conflicts to be meaningful, got {raw}"
    );
    assert!(
        smoothed <= allowed,
        "raw {raw} -> smoothed {smoothed} (allowed {allowed})"
    );
    assert!(smoothed * 5 <= raw);
}

#[test]
fn some_rare_waived_people_do_survive() {
    // Rare pairs are flagged, not forced apart: across many people a waived conflict persists.
    let r1 = engine().rules.get("R002").unwrap();
    let waived = (0..20_000u64)
        .filter(|&s| personality_sim::coherence::waiver_roll(r1, s, 0.03))
        .count();
    assert!(
        (400..800).contains(&waived),
        "~3% of 20000 expected, got {waived}"
    );
}

#[test]
fn hard_rules_are_never_waived_over_100k_seeds() {
    let hard: Vec<&str> = engine()
        .rules
        .rules
        .iter()
        .filter(|r| r.hardness == Hardness::Hard)
        .map(|r| r.id.as_str())
        .collect();
    assert!(hard.len() >= 5);
    let mut soft_waivers = 0usize;
    for seed in 0..100_000u64 {
        for chance in [0.03, 1.0] {
            let waived = engine().rules.waived_ids(seed, chance);
            assert!(
                waived.iter().all(|id| !hard.contains(id)),
                "hard rule waived at seed {seed}"
            );
            if chance < 1.0 {
                soft_waivers += waived.len();
            }
        }
    }
    assert!(soft_waivers > 0);
}

#[test]
fn hard_conflicts_are_resolved_even_when_every_soft_rule_is_waived() {
    let hard_rules: Vec<_> = engine()
        .rules
        .rules
        .iter()
        .filter(|r| r.hardness == Hardness::Hard)
        .collect();
    for seed in 0..5000u64 {
        let mut cfg = GenerateConfig::new(seed);
        cfg.smooth.waiver_chance = 1.0;
        let v = engine().base_layer(&cfg).unwrap().values;
        for r in &hard_rules {
            if r.is_active(&v) {
                assert!(
                    r.tension(&v) < 0.05,
                    "seed {seed}: hard rule {} left at {:.2}",
                    r.id,
                    r.tension(&v)
                );
            }
        }
    }
}

#[test]
fn smoothing_does_not_collapse_the_distribution() {
    let n = 1500u64;
    let raw: Vec<_> = (0..n)
        .map(|s| person_with(&GenerateConfig::new(s).without_smoothing()))
        .collect();
    let smooth: Vec<_> = (0..n).map(person).collect();
    for def in engine()
        .schema
        .defs()
        .iter()
        .filter(|d| !d.is_derived() || d.layer == personality_sim::traits::Layer::Worldview)
    {
        let col = |ps: &[personality_sim::Person]| -> Vec<f64> {
            ps.iter().filter_map(|p| p.value(&def.id)).collect()
        };
        let (vr, vs) = (variance(&col(&raw)), variance(&col(&smooth)));
        assert!(vs > 0.01, "{}: variance {vs:.4} collapsed", def.id);
        assert!(vs > 0.6 * vr, "{}: variance {vr:.4} -> {vs:.4}", def.id);
    }
}

#[test]
fn deep_traits_move_less_than_surface_opinions() {
    let n = 3000u64;
    let mean_shift = |id: &str| -> f64 {
        (0..n)
            .map(|s| {
                let p = person(s);
                let t = p.get(id).unwrap();
                (t.value - t.raw).abs()
            })
            .sum::<f64>()
            / n as f64
    };
    let empathy = mean_shift("empathy");
    let opinion = mean_shift("economic_left_radicalism");
    assert!(
        empathy < opinion,
        "empathy {empathy:.5} vs opinion {opinion:.5}"
    );
}

#[test]
fn zero_coherence_means_chaos_and_no_smoothing_means_no_changes() {
    for seed in 0..300 {
        let mut cfg = GenerateConfig::new(seed);
        cfg.smooth.strength = 0.0;
        let a = engine().base_layer(&cfg).unwrap();
        assert_eq!(a.raw, a.values);
        let b = base(seed, false);
        assert_eq!(b.raw, b.values);
    }
}

#[test]
fn explain_log_records_adjustments() {
    let mut found = false;
    for seed in 0..500 {
        let mut cfg = GenerateConfig::new(seed);
        cfg.log_adjustments = true;
        let p = person_with(&cfg);
        for r in &p.smoothing {
            for a in &r.adjustments {
                assert!((a.to - a.from).abs() > 1e-4 && !a.rule_id.is_empty());
                found = true;
            }
        }
    }
    assert!(found);
}
