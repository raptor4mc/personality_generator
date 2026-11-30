mod common;

use common::*;
use personality_sim::coherence::Stage;
use personality_sim::sampling::sample_base;
use personality_sim::{Error, GenerateConfig};

#[test]
fn all_values_stay_in_unit_interval() {
    for seed in 0..300 {
        for cfg in [
            GenerateConfig::new(seed),
            GenerateConfig::new(seed).without_smoothing(),
            GenerateConfig::new(seed)
                .with_override("empathy", 1.0)
                .with_override("anxiety", 0.0),
        ] {
            let p = person_with(&cfg);
            for t in &p.traits {
                assert!((0.0..=1.0).contains(&t.value), "{} = {}", t.id, t.value);
                assert!((0.0..=1.0).contains(&t.raw), "{} raw = {}", t.id, t.raw);
            }
        }
    }
}

#[test]
fn schema_meets_size_requirements() {
    let s = &engine().schema;
    let base = s.defs().iter().filter(|d| !d.is_derived()).count();
    let derived = s.defs().iter().filter(|d| d.is_derived()).count();
    assert!(base >= 50, "{base} base traits");
    assert!(derived >= 40, "{derived} derived traits");
    assert!(engine().rules.rules.len() >= 30);
    assert!(engine().clusters.clusters.len() >= 3);
}

#[test]
fn narcissism_is_absent_when_egoism_is_low_and_present_only_when_unlocked() {
    // Smoothing off so values cannot change after the unlock check.
    let (mut present, mut absent) = (0, 0);
    for seed in 0..2000 {
        let mut cfg = GenerateConfig::new(seed).without_smoothing();
        cfg.age = Some(35);
        let p = person_with(&cfg);
        let egoism = p.value("egoism").unwrap();
        let validation = p.value("need_for_validation").unwrap();
        match p.value("narcissism") {
            Some(_) => {
                present += 1;
                assert!(
                    egoism > 0.65 && validation > 0.5,
                    "seed {seed}: unlocked wrongly"
                );
            }
            None => {
                absent += 1;
                assert!(
                    egoism <= 0.65 || validation <= 0.5,
                    "seed {seed}: should be unlocked"
                );
            }
        }
        // Dependents of an absent narcissism are absent too.
        if p.value("narcissism").is_none() {
            assert!(p.value("entitlement").is_none() && p.value("fragile_ego").is_none());
        }
    }
    assert!(
        present > 20,
        "narcissism should occur sometimes ({present})"
    );
    assert!(absent > present, "narcissism should be the exception");
}

#[test]
fn fragile_ego_needs_low_self_esteem_stability() {
    for seed in 0..3000 {
        // Age 35 is the life-stage pivot, so no modifier shifts values after derivation.
        let mut cfg = GenerateConfig::new(seed).without_smoothing();
        cfg.age = Some(35);
        let p = person_with(&cfg);
        if p.value("fragile_ego").is_some() {
            assert!(p.value("narcissism").is_some());
            assert!(p.value("self_esteem_stability").unwrap() < 0.4);
        }
    }
}

#[test]
fn overriding_self_confidence_raises_egoism_on_average() {
    let n = 1000;
    let (mut base, mut forced) = (0.0, 0.0);
    for seed in 0..n {
        base += person(seed).value("egoism").unwrap();
        forced += person_with(&GenerateConfig::new(seed).with_override("self_confidence", 1.0))
            .value("egoism")
            .unwrap();
    }
    let (base, forced) = (base / n as f64, forced / n as f64);
    assert!(forced > base + 0.03, "mean egoism {base:.3} -> {forced:.3}");
}

#[test]
fn overrides_are_pinned_and_validated() {
    let p = person_with(
        &GenerateConfig::new(5)
            .with_override("religiosity", 0.99)
            .with_override("anti_religious_ideology", 0.99),
    );
    assert_eq!(p.value("religiosity"), Some(0.99));
    assert_eq!(p.value("anti_religious_ideology"), Some(0.99));
    let bad = engine().generate(&GenerateConfig::new(1).with_override("nope", 0.5));
    assert!(matches!(bad, Err(Error::UnknownTrait { .. })));
    let bad = engine().generate(&GenerateConfig::new(1).with_override("empathy", 1.5));
    assert!(matches!(bad, Err(Error::InvalidOverride(_))));
}

#[test]
fn life_stage_lowers_risk_tolerance_with_age() {
    let mut young = GenerateConfig::new(11).without_smoothing();
    young.age = Some(20);
    let mut old = young.clone();
    old.age = Some(75);
    let (y, o) = (person_with(&young), person_with(&old));
    assert!(o.value("risk_tolerance").unwrap() < y.value("risk_tolerance").unwrap());
    assert!(o.value("patience").unwrap() > y.value("patience").unwrap());
}

#[test]
fn statistical_sanity_of_base_sampling() {
    let schema = &engine().schema;
    let n = 4000u64;
    let samples: Vec<_> = (0..n).map(|s| sample_base(schema, s).unwrap()).collect();
    let (mut default_sum, mut default_cnt) = (0.0, 0.0);
    for def in schema.defs().iter().filter(|d| !d.is_derived()) {
        let mean = samples.iter().map(|v| v[def.idx].unwrap()).sum::<f64>() / n as f64;
        let expected = match &def.kind {
            personality_sim::traits::TraitKind::Base { dist, .. } => dist.mean(),
            _ => unreachable!(),
        };
        assert!(
            (mean - expected).abs() < 0.04,
            "{}: mean {mean:.3} vs {expected:.3}",
            def.id
        );
        if (expected - 0.5).abs() < 1e-9 {
            default_sum += mean;
            default_cnt += 1.0;
        }
    }
    assert!((default_sum / default_cnt - 0.5).abs() < 0.01);
}

#[test]
fn beta_sampling_makes_extremes_rarer_than_uniform() {
    let schema = &engine().schema;
    let i = schema.index_of("imagination").unwrap();
    let extreme = (0..5000u64)
        .filter(|&s| {
            let v = sample_base(schema, s).unwrap()[i].unwrap();
            !(0.1..=0.9).contains(&v)
        })
        .count();
    assert!(
        (extreme as f64 / 5000.0) < 0.08,
        "uniform would give 0.20, got {}",
        extreme as f64 / 5000.0
    );
}

#[test]
fn every_pipeline_stage_reports_and_final_pass_covers_all_layers() {
    let mut cfg = GenerateConfig::new(3);
    cfg.log_adjustments = true;
    let p = person_with(&cfg);
    let stages: Vec<Stage> = p.smoothing.iter().map(|r| r.stage).collect();
    assert_eq!(
        stages,
        vec![
            Stage::Base,
            Stage::Tier1,
            Stage::Tier2,
            Stage::Worldview,
            Stage::Final
        ]
    );
    assert!(p.worldview.compass.is_some());
    assert!((3..=6).contains(&p.summary.text.matches(". ").count().saturating_add(1)));
}

#[test]
fn inspect_lists_inputs_and_dependents() {
    let e = engine();
    let i = e.inspect("egoism", None).unwrap();
    assert!(i.inputs.iter().any(|x| x.id == "modesty" && x.weight < 0.0));
    assert!(i.feeds.iter().any(|(id, _)| id == "narcissism"));
    assert!(e.inspect("nope", None).is_err());
}

#[test]
fn data_directory_round_trips() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let from_disk = personality_sim::Engine::from_dir(&dir).unwrap();
    let a = from_disk.generate(&GenerateConfig::new(8)).unwrap();
    assert_eq!(a.value("empathy"), person(8).value("empathy"));
}

fn pearson(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let cov: f64 = xs.iter().zip(ys).map(|(x, y)| (x - mx) * (y - my)).sum();
    let (vx, vy): (f64, f64) = (
        xs.iter().map(|x| (x - mx).powi(2)).sum(),
        ys.iter().map(|y| (y - my).powi(2)).sum(),
    );
    cov / (vx * vy).sqrt()
}

#[test]
fn correlations_emerge_from_factor_space_without_listing_pairs() {
    let schema = &engine().schema;
    let n = 6000u64;
    let samples: Vec<_> = (0..n).map(|s| sample_base(schema, s).unwrap()).collect();
    let col = |id: &str| -> Vec<f64> {
        let i = schema.index_of(id).unwrap();
        samples.iter().map(|v| v[i].unwrap()).collect()
    };
    // Same-domain facets correlate clearly, in the direction real facets do.
    let r = |a: &str, b: &str| pearson(&col(a), &col(b));
    assert!(r("anxiety", "anger_proneness") > 0.35);
    assert!(r("sociability", "assertiveness") > 0.35);
    assert!(r("empathy", "trust") > 0.3);
    assert!(r("self_discipline", "orderliness") > 0.4);
    assert!(r("imagination", "aesthetic_sensitivity") > 0.3);
    assert!(r("anxiety", "self_esteem_stability") < -0.4);
    // Higher-order structure: neuroticism opposes conscientiousness, traditionalism opposes openness.
    assert!(r("anxiety", "self_discipline") < -0.15);
    assert!(r("religiosity", "novelty_seeking") < -0.1);
    // Unrelated facets stay near zero.
    assert!(r("humor", "orderliness").abs() < 0.15);
    // The empirical (marginally transformed) correlation tracks the latent one implied by the loadings.
    let mut worst: f64 = 0.0;
    let base: Vec<usize> = schema
        .defs()
        .iter()
        .filter(|d| !d.is_derived())
        .map(|d| d.idx)
        .collect();
    for (k, &a) in base.iter().enumerate().step_by(5) {
        for &b in base.iter().skip(k + 1).step_by(7) {
            let implied = schema.implied_correlation(a, b).unwrap();
            let (ia, ib) = (&schema.defs()[a].id, &schema.defs()[b].id);
            worst = worst.max((pearson(&col(ia), &col(ib)) - implied).abs());
        }
    }
    assert!(
        worst < 0.1,
        "empirical vs implied correlation off by {worst:.3}"
    );
}

#[test]
fn adding_a_trait_leaves_everyone_elses_values_unchanged() {
    // Stream independence: a new trait appended to the data must not perturb existing traits.
    let base = include_str!("../data/base_traits.ron");
    let derived = include_str!("../data/derived_traits.ron");
    let extra = base.replacen(
        "    traits: [",
        "    traits: [\n        (id: \"zz_new\", name: \"New\", category: \"Test\", left_pole: \"a\", right_pole: \"b\", anchor: 0.5, loadings: [(\"openness\", 0.5)]),",
        1,
    );
    let s1 = personality_sim::traits::Schema::from_ron_strs(base, derived).unwrap();
    let s2 = personality_sim::traits::Schema::from_ron_strs(&extra, derived).unwrap();
    let (a, b) = (sample_base(&s1, 9).unwrap(), sample_base(&s2, 9).unwrap());
    for def in s1.defs().iter().filter(|d| !d.is_derived()) {
        assert_eq!(a[def.idx], b[s2.index_of(&def.id).unwrap()], "{}", def.id);
    }
}

#[test]
fn bad_factor_models_are_rejected() {
    use personality_sim::traits::Schema;
    let t = r#"(id:"a",name:"A",category:"c",left_pole:"l",right_pole:"r",anchor:0.5,loadings:[("f",0.9),("g",0.9)])"#;
    let derived = "(traits:[])";
    // Loadings that explain more than 100% of the variance.
    let src = format!(r#"(factors:["f","g"],traits:[{t}])"#);
    assert!(Schema::from_ron_strs(&src, derived).is_err());
    // Contradictory factor correlations (not positive definite).
    let src = r#"(factors:["f","g","h"],factor_correlations:[("f","g",0.9),("g","h",0.9),("f","h",-0.9)],traits:[])"#;
    assert!(matches!(
        Schema::from_ron_strs(src, derived),
        Err(personality_sim::Error::InvalidData { .. })
    ));
    // Unknown factor.
    let src = r#"(factors:["f"],traits:[(id:"a",name:"A",category:"c",left_pole:"l",right_pole:"r",anchor:0.5,loadings:[("zz",0.5)])])"#;
    assert!(Schema::from_ron_strs(src, derived).is_err());
}
