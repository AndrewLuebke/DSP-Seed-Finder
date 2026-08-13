#![cfg(not(target_arch = "wasm32"))]

//! Headless batch search: `dsp_seed search --rules rules.json [options]`.
//!
//! Runs the same rule evaluation as the websocket server, but owns the seed
//! range itself, so many-core machines are never starved by the browser's
//! batch round-trips. Hits are appended to the output file as
//! `seed<TAB>comma-separated star indexes`; a sidecar progress file makes
//! interrupted runs resumable with --resume (a re-run may repeat hits from
//! the last unfinished chunk; the output is append-only).

use std::fs;
use std::io::Write;
use std::time::Instant;

use rayon::prelude::*;

use crate::data::game_desc::GameDesc;
use crate::transform_rules::{transform_rules, Rules};
use crate::worldgen::galaxy_gen::find_stars;

const CHUNK: i32 = 65536;
pub const SEED_SPACE_END: i32 = 100_000_000;

pub const USAGE: &str = "\
Usage: dsp_seed search --rules <rules.json> [options]

Options:
  --rules <file>                Rule tree as JSON (same schema as the web UI's
                                websocket Setup message). Required.
  --star-count <n>              Stars per galaxy, 32..=64 (default 64)
  --resource-multiplier <x>     Resource multiplier (default 1.0)
  --range <start:end>           Seed range, end exclusive (default 0:100000000)
  --threads <n>                 Worker threads (default: all cores)
  --out <file>                  Output file (default results.tsv)
  --resume                      Continue from <out>.progress
";

struct Args {
    rules_path: String,
    star_count: usize,
    resource_multiplier: f32,
    range: (i32, i32),
    threads: usize,
    out: String,
    resume: bool,
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut args = Args {
        rules_path: String::new(),
        star_count: 64,
        resource_multiplier: 1.0,
        range: (0, SEED_SPACE_END),
        threads: 0,
        out: "results.tsv".to_string(),
        resume: false,
    };
    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .map(|s| s.to_string())
                .ok_or_else(|| format!("{} requires a value", name))
        };
        match flag.as_str() {
            "--rules" => args.rules_path = value("--rules")?,
            "--star-count" => {
                args.star_count = value("--star-count")?
                    .parse()
                    .map_err(|e| format!("--star-count: {}", e))?;
                if args.star_count < 32 || args.star_count > 64 {
                    return Err("--star-count must be in 32..=64".to_string());
                }
            }
            "--resource-multiplier" => {
                args.resource_multiplier = value("--resource-multiplier")?
                    .parse()
                    .map_err(|e| format!("--resource-multiplier: {}", e))?
            }
            "--range" => {
                let v = value("--range")?;
                let (start, end) = v
                    .split_once(':')
                    .ok_or_else(|| "--range must be start:end".to_string())?;
                args.range = (
                    start.parse().map_err(|e| format!("--range start: {}", e))?,
                    end.parse().map_err(|e| format!("--range end: {}", e))?,
                );
                if args.range.0 < 0 || args.range.1 > SEED_SPACE_END || args.range.0 >= args.range.1
                {
                    return Err(format!(
                        "--range must satisfy 0 <= start < end <= {}",
                        SEED_SPACE_END
                    ));
                }
            }
            "--threads" => {
                args.threads = value("--threads")?
                    .parse()
                    .map_err(|e| format!("--threads: {}", e))?
            }
            "--out" => args.out = value("--out")?,
            "--resume" => args.resume = true,
            other => return Err(format!("unknown option {}", other)),
        }
    }
    if args.rules_path.is_empty() {
        return Err("--rules is required".to_string());
    }
    Ok(args)
}

pub fn run(argv: &[String]) -> Result<(), String> {
    let args = parse_args(argv)?;

    let rules_json = fs::read_to_string(&args.rules_path)
        .map_err(|e| format!("reading {}: {}", args.rules_path, e))?;
    let rules: Rules = serde_json::from_str(&rules_json)
        .map_err(|e| format!("parsing {}: {}", args.rules_path, e))?;
    let rule = transform_rules(rules);

    let game = GameDesc {
        star_count: args.star_count,
        resource_multiplier: args.resource_multiplier,
        hive_initial_colonize: 1.0,
        hive_max_density: 1.0,
        use_actual_veins: false,
    };

    if args.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()
            .map_err(|e| format!("thread pool: {}", e))?;
    }

    let progress_path = format!("{}.progress", args.out);
    let mut start = args.range.0;
    if args.resume {
        if let Ok(text) = fs::read_to_string(&progress_path) {
            let resumed: i32 = text
                .trim()
                .parse()
                .map_err(|e| format!("parsing {}: {}", progress_path, e))?;
            if resumed >= args.range.1 {
                eprintln!("Nothing to resume: range already complete.");
                return Ok(());
            }
            start = resumed.max(start);
            eprintln!("Resuming from seed {}.", start);
        }
    }

    let mut out = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.out)
        .map_err(|e| format!("opening {}: {}", args.out, e))?;

    let begun = Instant::now();
    let mut done: i64 = 0;
    let total = (args.range.1 - start) as i64;
    let mut total_hits: u64 = 0;
    let mut last_report = Instant::now();

    let mut chunk_start = start;
    while chunk_start < args.range.1 {
        let chunk_end = (chunk_start + CHUNK).min(args.range.1);
        let hits: Vec<(i32, u64)> = (chunk_start..chunk_end)
            .into_par_iter()
            .filter_map(|seed| {
                let mask = find_stars(seed, &game, &rule);
                if mask != 0 {
                    Some((seed, mask))
                } else {
                    None
                }
            })
            .collect();

        let mut lines = String::new();
        for (seed, mask) in &hits {
            let indexes: Vec<String> = (0..64)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| i.to_string())
                .collect();
            lines.push_str(&format!("{}\t{}\n", seed, indexes.join(",")));
        }
        out.write_all(lines.as_bytes())
            .and_then(|_| out.flush())
            .map_err(|e| format!("writing {}: {}", args.out, e))?;
        fs::write(&progress_path, chunk_end.to_string())
            .map_err(|e| format!("writing {}: {}", progress_path, e))?;

        total_hits += hits.len() as u64;
        done += (chunk_end - chunk_start) as i64;
        chunk_start = chunk_end;

        if last_report.elapsed().as_secs() >= 2 || chunk_start >= args.range.1 {
            let rate = (done as f64) / begun.elapsed().as_secs_f64();
            let remaining = (total - done) as f64 / rate;
            eprintln!(
                "seed {:>9} | {:>5.1}% | {:>9.0} seeds/s | {} hits | ETA {:.0}s",
                chunk_start,
                (done as f64) * 100.0 / (total as f64),
                rate,
                total_hits,
                remaining
            );
            last_report = Instant::now();
        }
    }

    println!(
        "Searched {} seeds in {:.1}s: {} hits -> {}",
        total,
        begun.elapsed().as_secs_f64(),
        total_hits,
        args.out
    );
    Ok(())
}
