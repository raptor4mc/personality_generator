//! Command-line interface for the personality simulator.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, Parser, Subcommand, ValueEnum};
use personality_sim::output::{
    render_compare, render_explain, render_inspect, render_json, render_person,
};
use personality_sim::{Engine, Error, GenerateConfig, Result};

#[derive(Parser)]
#[command(
    name = "personality-sim",
    version,
    about = "Procedural, internally consistent personality simulator"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// Load data/*.ron from this directory instead of the embedded copy (edit without recompiling).
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    /// Disable coloured output.
    #[arg(long, global = true)]
    no_color: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Generate one or more people.
    Generate(GenerateArgs),
    /// Show how a trait is defined and which inputs feed it.
    Inspect(InspectArgs),
    /// Compare two people side by side.
    Compare(CompareArgs),
    /// Print a log of every adjustment made by the coherence pass.
    ExplainSmoothing(ExplainArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Text,
    Json,
}

/// Options shared by every command that builds a person.
#[derive(Args)]
struct SimArgs {
    /// Force a trait value and watch the consequences ripple through (repeatable).
    #[arg(long = "override", value_name = "TRAIT=VALUE")]
    overrides: Vec<String>,
    /// Coherence (smoothing) strength: 0.0 = chaos, 1.0 = strict.
    #[arg(long, default_value_t = 1.0, value_parser = unit_interval)]
    coherence: f64,
    /// Disable the coherence pass entirely (to compare raw vs. smoothed).
    #[arg(long)]
    no_smooth: bool,
    /// Fix the age (default: derived from the seed, 18-80).
    #[arg(long)]
    age: Option<u32>,
}

#[derive(Args)]
struct GenerateArgs {
    /// RNG seed (default: taken from the clock and printed).
    #[arg(long)]
    seed: Option<u64>,
    /// Output format.
    #[arg(long, value_enum, default_value_t = Format::Text)]
    format: Format,
    /// How many people to generate (seeds N, N+1, ...).
    #[arg(long, default_value_t = 1)]
    count: u64,
    #[command(flatten)]
    sim: SimArgs,
}

#[derive(Args)]
struct InspectArgs {
    /// Trait id, e.g. `egoism`.
    trait_id: String,
    /// Also show this seeded person's actual input values and contributions.
    #[arg(long)]
    seed: Option<u64>,
    #[command(flatten)]
    sim: SimArgs,
}

#[derive(Args)]
struct CompareArgs {
    /// Give exactly two seeds: `--seed A --seed B`.
    #[arg(long, required = true)]
    seed: Vec<u64>,
    #[command(flatten)]
    sim: SimArgs,
}

#[derive(Args)]
struct ExplainArgs {
    /// Seed of the person whose smoothing log to print.
    #[arg(long)]
    seed: u64,
    #[command(flatten)]
    sim: SimArgs,
}

fn unit_interval(s: &str) -> std::result::Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err("must be between 0.0 and 1.0".to_owned())
    }
}

/// Writes a line to stdout, silently tolerating a closed pipe (e.g. `| head`).
fn emit(text: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stdout(), "{text}");
}

fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

fn parse_overrides(list: &[String]) -> Result<BTreeMap<String, f64>> {
    list.iter()
        .map(|s| {
            let (k, v) = s
                .split_once('=')
                .ok_or_else(|| Error::InvalidOverride(s.clone()))?;
            let v: f64 = v
                .trim()
                .parse()
                .map_err(|_| Error::InvalidOverride(s.clone()))?;
            Ok((k.trim().to_owned(), v))
        })
        .collect()
}

fn config(seed: u64, sim: &SimArgs, log: bool) -> Result<GenerateConfig> {
    let mut cfg = GenerateConfig::new(seed);
    cfg.age = sim.age;
    cfg.smooth.enabled = !sim.no_smooth;
    cfg.smooth.strength = sim.coherence;
    cfg.overrides = parse_overrides(&sim.overrides)?;
    cfg.log_adjustments = log;
    Ok(cfg)
}

fn run(cli: Cli) -> Result<()> {
    if cli.no_color {
        colored::control::set_override(false);
    }
    let engine = match &cli.data_dir {
        Some(dir) => Engine::from_dir(dir)?,
        None => Engine::embedded()?,
    };
    match cli.command {
        Command::Generate(a) => {
            let seed = a.seed.unwrap_or_else(clock_seed);
            let people = (0..a.count.max(1))
                .map(|i| engine.generate(&config(seed.wrapping_add(i), &a.sim, false)?))
                .collect::<Result<Vec<_>>>()?;
            match a.format {
                Format::Json => emit(&render_json(&people)?),
                Format::Text => {
                    for p in &people {
                        emit(&render_person(p));
                    }
                }
            }
        }
        Command::Inspect(a) => {
            let person = match a.seed {
                Some(s) => Some(engine.generate(&config(s, &a.sim, false)?)?),
                None => None,
            };
            emit(&render_inspect(
                &engine.inspect(&a.trait_id, person.as_ref())?,
            ));
        }
        Command::Compare(a) => {
            let [x, y] = a.seed[..] else {
                return Err(Error::InvalidData {
                    context: "compare".to_owned(),
                    reason: "exactly two --seed values are required".to_owned(),
                });
            };
            let pa = engine.generate(&config(x, &a.sim, false)?)?;
            let pb = engine.generate(&config(y, &a.sim, false)?)?;
            emit(&render_compare(&pa, &pb));
        }
        Command::ExplainSmoothing(a) => {
            let p = engine.generate(&config(a.seed, &a.sim, true)?)?;
            emit(&render_explain(&p));
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
