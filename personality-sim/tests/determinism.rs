mod common;

use common::*;
use personality_sim::GenerateConfig;
use personality_sim::output::render_json;

#[test]
fn same_seed_same_person_including_smoothing() {
    for seed in [0, 1, 42, 9_999, u64::MAX] {
        let mut cfg = GenerateConfig::new(seed);
        cfg.log_adjustments = true;
        let a = render_json(&[person_with(&cfg)]).unwrap();
        let b = render_json(&[person_with(&cfg)]).unwrap();
        assert_eq!(a, b, "seed {seed} was not deterministic");
    }
}

#[test]
fn different_seeds_give_different_people() {
    let a = person(1);
    let b = person(2);
    assert_ne!(a.value("empathy"), b.value("empathy"));
}

#[test]
fn smoothing_is_deterministic_for_the_same_seed() {
    for seed in 0..200 {
        let mut cfg = GenerateConfig::new(seed);
        cfg.log_adjustments = true;
        let a = person_with(&cfg);
        let b = person_with(&cfg);
        assert_eq!(a.smoothing.len(), b.smoothing.len());
        for (x, y) in a.smoothing.iter().zip(&b.smoothing) {
            assert_eq!(x.adjustments.len(), y.adjustments.len());
            assert!((x.tension_after - y.tension_after).abs() < 1e-15);
        }
    }
}

#[test]
fn adding_unrelated_overrides_does_not_change_other_base_traits() {
    // Independent RNG streams: pinning one trait leaves unrelated raw samples untouched.
    let plain = engine().base_layer(&GenerateConfig::new(77)).unwrap();
    let pinned = engine()
        .base_layer(&GenerateConfig::new(77).with_override("humor", 0.99))
        .unwrap();
    let i = engine().schema.index_of("sadistic_streak").unwrap();
    assert_eq!(plain.raw[i], pinned.raw[i]);
}
