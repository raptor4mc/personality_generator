# personality-sim

A procedural personality simulator (Rust library + CLI). Layer 0 is random; every later layer is
**derived** from earlier ones, and a **coherence pass** smooths contradictory combinations between
stages, so a person is internally consistent instead of random noise. Same seed → same person,
including the smoothing.

```
sample base → COHERENCE → Tier 1 → COHERENCE → Tier 2 → COHERENCE → worldview → COHERENCE (clusters)
            → life stage + mutations/sub-traits → FINAL COHERENCE + remaining tensions
```

Nothing spawns new traits from a state that has not been smoothed first.

## Versions used

| | |
|---|---|
| Rust / cargo | **1.97.1** (edition 2024, `rust-version = "1.85"`), clippy 0.1.97, rustfmt 1.9.0 |
| rand / rand_chacha / rand_distr | **0.10.4** / **0.10.0** / **0.6.0** |
| ron / serde / serde_json | **0.12.3** / **1.0.229** / **1.0.154** |
| clap / thiserror / colored | **4.6.10** / **2.0.21** / **3.1.1** |

`rust-toolchain.toml` pins `channel = "stable"`. (In the sandbox this was built in, `rustup` could not
be reached, so 1.97.1 was installed from the distro package archive; on a normal machine run
`rustup update stable`.) rand 0.10 renamed `RngCore → Rng` and the old `Rng` extension trait →
`RngExt`; the code uses the 0.10 names and `rand_chacha::ChaCha8Rng` directly.

## Usage

```bash
cargo run --release -- generate --seed 42                    # one person, text
cargo run --release -- generate --seed 42 --format json      # machine-readable
cargo run --release -- generate --seed 100 --count 5         # seeds 100..104
cargo run --release -- generate --seed 7 --no-smooth         # raw, unsmoothed
cargo run --release -- generate --seed 7 --coherence 0.4     # looser smoothing (0 = chaos, 1 = strict)
cargo run --release -- generate --seed 7 --override self_confidence=0.95 --override modesty=0.05
cargo run --release -- generate --seed 7 --age 70
cargo run --release -- inspect egoism                        # inputs, weights, what it feeds, rules
cargo run --release -- inspect narcissism --seed 556         # …with that person's actual contributions
cargo run --release -- compare --seed 1 --seed 2             # side by side
cargo run --release -- explain-smoothing --seed 556          # log of every adjustment
cargo run --release -- --data-dir data generate --seed 1     # edited data files, no recompiling
```

Data files are embedded in the binary by default; `--data-dir <dir>` loads `data/*.ron` from disk instead.
Add `--no-color` to disable colour. Output bars look like:

```
Introverted [███░░░░░░░] Extroverted 0.31
```

Traits altered by smoothing are marked `* smoothed 0.94 → 0.79`.

## Sample: raw vs smoothed (seed 315)

Raw (`--no-smooth`) this person is 0.87 devout **and** 0.91 hard-materialist:

```
[R003 · unresolved · 0.48] Extreme religiosity vs. hard materialist philosophy [religiosity=0.87, materialist_philosophy=0.91]
```

`explain-smoothing --seed 315`:

```
── stage: base traits · tension 0.48 → 0.00 · 3 iteration(s) ──
  Rule R003 (Extreme religiosity vs. hard materialist philosophy): tension 0.48, lowered materialist_philosophy 0.91 -> 0.78 (3 step(s))
```

The low-anchor *opinion* (`materialist_philosophy`, anchor 0.4) yields; the deep trait (`religiosity`, 0.7) stays at 0.87,
and the person ends as a devout religious-traditionalist type with no remaining tension.

Smoothed summary:

> A 48-year-old, they stand out through: loyal (extreme), belonging-driven (strong), self-controlled (strong),
> trustworthy (strong), and deeply concerned (strong). By contrast, the opposite poles show in: gentle (extreme),
> harmless (extreme), peaceable (strong), deliberate (strong), and self-validating (strong). Politically they read as an
> authoritarian left traditionalist, closest to the “Religious traditionalist” ideology …

Archetypes: *Zealous believer · Wise elder-soul · Quiet intellectual* (at most the three strongest are shown).
Compass: *Authoritarian left traditionalist* (economic −0.35, social +0.47).

## Realism: personality space instead of hand-wired pairs

Base traits are not independent. Each has **coordinates in a latent factor space** (`loadings` in
`data/base_traits.ron`) on eight factors: the Big Five, honesty-humility (HEXACO), traditionalism and economic-right.
The factors correlate with each other (`factor_correlations`, e.g. conscientiousness with low neuroticism,
traditionalism with low openness). Sampling is a Gaussian copula: correlated factor scores + each trait's unique noise →
normal CDF → the trait's own Beta inverse CDF, so marginals stay Beta (extremes rare) while every pairwise correlation
falls out of the coordinates. Nobody lists pairs, and a new trait correlates with the right neighbours automatically.
A non-positive-definite (contradictory) factor matrix, or loadings explaining more than 100% of a trait's variance, is
rejected at load time.

Measured over 2 000 generated people (base traits), before and after:

| pair | hand-wired pairs | factor space | real facets (approx., from the literature) |
|---|---|---|---|
| anxiety ↔ anger | +0.06 | +0.53 | +0.4 – +0.5 |
| sociability ↔ assertiveness | +0.04 | +0.55 | +0.4 – +0.5 |
| empathy ↔ trust | +0.03 | +0.50 | +0.3 – +0.4 |
| self-discipline ↔ perfectionism | 0.00 | +0.34 | +0.3 |
| imagination ↔ aesthetic sensitivity | −0.02 | +0.46 | +0.4 – +0.5 |
| anxiety ↔ self-discipline | −0.03 | −0.31 | −0.2 – −0.3 |
| mean \|r\| over all 2 346 base pairs | 0.024 | 0.151 | ≈ 0.15 – 0.2 |

**Honest caveat:** the real-world column is recalled from the literature, and the loadings and factor correlations are
informed estimates, *not* fitted to a dataset. The structure is right; the exact numbers are not validated. To make it
truly empirical, replace the loadings/factor correlations with ones estimated from a real item-level dataset (e.g. IPIP-NEO)
— the data format does not change.

## Architecture

| file | role |
|---|---|
| `src/traits.rs` | trait definitions, `Schema` loading/validation (ids, ranges, layer order) |
| `src/expr.rs` | condition language (`a > 0.7 AND NOT b < 0.2`, `has(x)`) with crisp and fuzzy evaluation |
| `src/sampling.rs` | latent-factor Gaussian copula, Beta inverse-CDF tables, per-trait RNG streams |
| `src/derive.rs` | derivation DAG: Kahn topological sort, cycle detection, evaluation |
| `src/coherence.rs` | rules, tension scoring, iterative relaxation, waivers, ideology clusters |
| `src/worldview.rs` | labelled spectra, attachment style, political compass label |
| `src/archetype.rs` | archetype tags, templated summary, flagged contradictions |
| `src/pipeline.rs` | the ten-step pipeline, `Engine`, `Person`, `inspect` |
| `src/lifestage.rs` | age modifiers (`data/life_stage.ron`) |
| `src/output.rs`, `src/main.rs` | rendering and CLI |

**Data formats** (all RON, in `data/`): `base_traits.ron` (69 traits, 8 latent factors, factor correlations, loadings),
`derived_traits.ron` (70 traits: 18 Tier 1, 16 Tier 2, 24 worldview, 12 mutations),
`constraints.ron` (54 rules), `ideology_clusters.ron` (9 clusters), `life_stage.ron`.

**Key design choices**

- *Derived value* = `activation(avg(|w|·x) + bias + N(0, noise))`, using `1−x` for negative weights; locked inputs are
  skipped and weights renormalised. Activation: `Linear`, `Sigmoid(steepness)`, `Threshold(at)`.
- *Tension* of a rule is the fuzzy degree of its condition (AND = min, OR = max) in `[0, 1]`.
- *Relaxation*: for each violated rule the lowest-anchor movable trait yields and moves toward the compatible
  region by `strength × coherence × step × (0.3 + 0.7·tension) × (1 − 0.8·anchor)` — a pull, not a snap.
  Up to 20 iterations; the lowest-tension state seen is kept, so smoothing never makes things worse.
- *Frozen layers*: while a layer is smoothed only that layer can move; the final pass may touch everything.
  Overridden traits are pinned and never move.
- *Waivers*: a soft rule is waived for a person with probability 3% (pure function of `(seed, rule id)`), leaving a
  flagged *Tension* (a rare Christian socialist). Hard rules are never waived.
- *Worldview*: besides stricter pairwise rules, the person is scored against every ideology cluster and pulled
  *partially* toward the best fit (fading to zero for a good fit), with a hybrid cluster for liberation theology.
- *Determinism*: every factor, trait, noise term and waiver has its own ChaCha8 stream keyed by `(seed, label, id)`, so
  adding a trait never changes anyone else's values (there is a test for it).
- *Smoothing never stalls at a boundary*: any violation is pulled on (not just tensions above a floor), so values do not
  hug a threshold from the wrong side; only tensions ≥ 0.02 are *reported* as remaining contradictions.

## Adding a trait

*Base trait*: add one line to `data/base_traits.ron`. Its `loadings` place it in factor space, which is what makes it
correlate with the right traits (no pair list):

```ron
(id: "stubborn_pride", name: "Stubborn pride", category: "Values", left_pole: "Flexible", right_pole: "Proud",
 anchor: 0.5, dist: Beta(mean: 0.45, concentration: 4.0),
 loadings: [("agreeableness", -0.3), ("honesty_humility", -0.4), ("neuroticism", 0.2)]),
```

(`dist` and `loadings` are optional; no loadings means an independent trait. A new *factor* is added to `factors`,
with optional `factor_correlations`.) *Derived trait*: add to `data/derived_traits.ron`:

```ron
(id: "grandiosity", name: "Grandiosity", category: "Dark/light dynamics", layer: Tier2,
 left_pole: "Grounded", right_pole: "Grandiose", anchor: 0.4,
 inputs: [("egoism", 0.6), ("modesty", -0.5)], noise: 0.04, activation: Sigmoid(steepness: 7.0),
 unlock: "egoism > 0.6"),
```

Inputs must come from the same or an earlier layer; unknown ids, cycles and layer violations are rejected at load time
with a clear error. No Rust changes needed.

## Adding a constraint rule

Add to `data/constraints.ron`:

```ron
(id: "R055", description: "Pacifist vs. aggression", kind: Conflict,
 condition: "aggression_drive > 0.85 AND care_harm_sensitivity > 0.85",
 strength: 0.8, hardness: Soft),                       // resolution: Auto (default) | Yield(["id"]) | Both
```

Kinds: `Conflict`, `Requires`, `Correlation(a:…, b:…, relation: Together|Opposed, tolerance: 0.3)`.
Run with `--data-dir data` and `explain-smoothing` to see it fire.

## Tests and quality

```bash
cargo test            # 47 tests incl. 50 000-seed and 100 000-seed statistical checks (test profile is optimised)
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

Covered: determinism (incl. smoothing, and that adding a trait changes nobody's values), `[0,1]` bounds (smoothed, raw,
overridden), cycle detection, bad factor models rejected, unlock conditions, `self_confidence=1.0` raises mean egoism over
1000 seeds, base means ≈ their distribution means, **facet correlations emerge from factor space and match the implied
ones**, extreme religious + communist combos collapse after smoothing (except waived rare cases), tension never increases, hard rules
never waived over 100 000 seeds (even at waiver chance 1.0, hard conflicts are still resolved), anchor logic, and that
smoothing does not collapse trait variance. The library denies `clippy::unwrap_used` / `expect_used`.

## Known limitations

- Archetype and flagged-conflict tables are in `src/archetype.rs` (not RON), so editing them needs a rebuild.
- Factor loadings, factor correlations, and the hand-set worldview weights are informed estimates, not fitted to data.
- Only personality is modelled: upbringing, culture, class, trauma and situation are absent, and the smoothing makes
  people *more* internally consistent than real people (whose attitudes are loosely constrained) by design.
- Per-trait summary phrases are generated from pole names, so a few read stiffly ("seeks transcendence (extreme)").
- The `Both` resolution moves every violating trait, which can over-correct; prefer `Auto` or `Yield`.
