#![cfg(not(target_arch = "wasm32"))]

mod cli;
mod data;
mod rules;
mod tests;
mod transform_rules;
mod worldgen;

use data::game_desc::GameDesc;
use futures_util::{SinkExt, StreamExt};
use rayon::iter::{ParallelExtend, ParallelIterator};
use rayon::slice::ParallelSlice;
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;
use transform_rules::Rules;
use worldgen::galaxy_gen::{create_galaxy, find_stars};

use crate::data::galaxy::Galaxy;
use crate::data::rule::Rule;
use crate::transform_rules::transform_rules;

fn bench() {
    use std::time::Instant;
    let game = GameDesc {
        star_count: 64,
        resource_multiplier: 1.0,
        hive_initial_colonize: 1.0,
        hive_max_density: 1.0,
        use_actual_veins: false,
    };
    let game_actual = GameDesc {
        use_actual_veins: true,
        ..game
    };

    let scenarios: Vec<(&str, GameDesc, Rules, i32)> = vec![
        (
            "cheap: luminosity>=4 (stars only)",
            game,
            Rules::Luminosity(rules::luminosity::RuleLuminosity {
                condition: data::rule::Condition::Gte(4.0),
            }),
            200_000,
        ),
        (
            "mid: planet_count>=6 (lazy planets)",
            game,
            Rules::PlanetCount(rules::planet_count::RulePlanetCount {
                exclude_giant: false,
                condition: data::rule::Condition::Gte(6.0),
            }),
            50_000,
        ),
        (
            "veins-est: avg iron >= 10M (estimated)",
            game,
            Rules::AverageVeinAmount(rules::average_vein_amount::RuleAverageVeinAmount {
                use_actual: false,
                condition: data::rule::Condition::Gte(10_000_000.0),
                vein: data::enums::VeinType::Iron,
            }),
            20_000,
        ),
        (
            "veins-actual: avg iron >= 10M (actual)",
            game_actual,
            Rules::AverageVeinAmount(rules::average_vein_amount::RuleAverageVeinAmount {
                use_actual: true,
                condition: data::rule::Condition::Gte(10_000_000.0),
                vein: data::enums::VeinType::Iron,
            }),
            2_000,
        ),
    ];

    let filter = std::env::args().nth(2).unwrap_or_default();
    for (name, g, rule, n) in scenarios {
        if !filter.is_empty() && !name.starts_with(&filter) {
            continue;
        }
        let rule = transform_rules(rule);
        let n = std::env::var("BENCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(n);
        let start = Instant::now();
        let mut hits = 0_u64;
        for seed in 0..n {
            let star_indexes = find_stars(seed, &g, &rule);
            if star_indexes != 0 {
                hits += 1;
            }
        }
        let elapsed = start.elapsed();
        let per_seed = elapsed.as_secs_f64() / (n as f64);
        println!(
            "{:<42} {:>8} seeds in {:>7.2?}s = {:>9.1} seeds/s ({:.1} us/seed), {} hit",
            name,
            n,
            elapsed.as_secs_f64(),
            (n as f64) / elapsed.as_secs_f64(),
            per_seed * 1e6,
            hits
        );
    }

    // full galaxy generation (viewer path)
    if !filter.is_empty() {
        return;
    }
    let start = std::time::Instant::now();
    let n = 5_000;
    for seed in 0..n {
        let habitable_count = Cell::new(0_i32);
        let galaxy = create_galaxy(seed, &game, &habitable_count);
        std::hint::black_box(&galaxy);
    }
    let elapsed = start.elapsed();
    println!(
        "{:<42} {:>8} seeds in {:>7.2?}s = {:>9.1} seeds/s ({:.1} us/seed)",
        "create_galaxy full (names, no veins)",
        n,
        elapsed.as_secs_f64(),
        (n as f64) / elapsed.as_secs_f64(),
        elapsed.as_secs_f64() / (n as f64) * 1e6
    );
}

fn pose_histogram() {
    use rayon::prelude::*;
    let n: i32 = std::env::var("BENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000_000);
    let star_counts: Vec<usize> = std::env::var("STAR_COUNTS")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.parse().ok()).collect())
        .unwrap_or_else(|| vec![32, 64]);
    for star_count in star_counts {
        let start = std::time::Instant::now();
        let hist = (0..n)
            .into_par_iter()
            .fold(
                || vec![0_u64; 70],
                |mut acc, seed| {
                    let len = worldgen::galaxy_gen::probe_pose_len(seed, star_count);
                    acc[len.min(69)] += 1;
                    acc
                },
            )
            .reduce(
                || vec![0_u64; 70],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let short: u64 = hist[..star_count].iter().sum();
        println!(
            "star_count={}: {} of {} seeds SHORT (<{}), {:.4}%  [{:.1}s]",
            star_count,
            short,
            n,
            star_count,
            (short as f64) * 100.0 / (n as f64),
            start.elapsed().as_secs_f64()
        );
        for (len, count) in hist.iter().enumerate() {
            if *count > 0 {
                println!("  len {:>2}: {}", len, count);
            }
        }
    }
}

fn vein_stats() {
    use crate::data::planet_raw_data::{
        MAX_DISTINCT_EVALS, RAWDATA_COUNT, TOTAL_DISTINCT_EVALS, TOTAL_QUERY_CALLS,
    };
    use std::sync::atomic::Ordering;
    let n: i32 = std::env::var("BENCH_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let game = GameDesc {
        star_count: 64,
        resource_multiplier: 1.0,
        hive_initial_colonize: 1.0,
        hive_max_density: 1.0,
        use_actual_veins: true,
    };
    for seed in 0..n {
        let habitable_count = Cell::new(0_i32);
        let galaxy = create_galaxy(seed, &game, &habitable_count);
        for sp in galaxy.stars.iter() {
            for planet in sp.get_planets() {
                std::hint::black_box(planet.get_actual_veins());
            }
        }
    }
    let start = std::time::Instant::now();
    {
        let habitable_count = Cell::new(0_i32);
        let galaxy = create_galaxy(777, &game, &habitable_count);
        for sp in galaxy.stars.iter() {
            for planet in sp.get_planets() {
                std::hint::black_box(planet.get_actual_veins());
            }
        }
    }
    let one_galaxy = start.elapsed().as_secs_f64();

    let planets = RAWDATA_COUNT.load(Ordering::Relaxed);
    let distinct = TOTAL_DISTINCT_EVALS.load(Ordering::Relaxed);
    let queries = TOTAL_QUERY_CALLS.load(Ordering::Relaxed);
    println!(
        "single-galaxy wall: {:.1} ms ({:.3} ms/planet at ~210 planets)",
        one_galaxy * 1e3,
        one_galaxy * 1e3 / 210.0
    );
    println!(
        "{} galaxies, {} PlanetRawData instances\n\
         query_height calls: {} total ({:.0}/planet)\n\
         distinct vertex evals: {} total, {:.0}/planet avg, {} max\n\
         grid coverage: {:.1}% avg, {:.1}% max (of 161604)",
        n,
        planets,
        queries,
        (queries as f64) / (planets as f64),
        distinct,
        (distinct as f64) / (planets as f64),
        MAX_DISTINCT_EVALS.load(Ordering::Relaxed),
        (distinct as f64) / (planets as f64) / 161604.0 * 100.0,
        (MAX_DISTINCT_EVALS.load(Ordering::Relaxed) as f64) / 161604.0 * 100.0
    );
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), std::io::Error> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("search") {
        if let Err(message) = cli::run(&argv[2..]) {
            eprintln!("Error: {}\n\n{}", message, cli::USAGE);
            std::process::exit(1);
        }
        return Ok(());
    }
    if std::env::args().any(|a| a == "bench") {
        bench();
        return Ok(());
    }
    if std::env::args().any(|a| a == "posehist") {
        pose_histogram();
        return Ok(());
    }
    if std::env::args().any(|a| a == "veinstats") {
        vein_stats();
        return Ok(());
    }
    println!("Starting...");
    let listener = TcpListener::bind("127.0.0.1:62879").await?;
    println!("Started.");
    println!("You may now turn on native mode to search.");
    while let Ok((stream, _)) = listener.accept().await {
        tokio::spawn(accept_connection(stream));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
enum IncomingMessage {
    Generate {
        seed: i32,
        game: GameDesc,
    },
    Setup {
        concurrency: usize,
        game: GameDesc,
        rule: Rules,
    },
    SearchStar {
        seed: i32,
        game: GameDesc,
        rule: Rules,
    },
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum OutgoingMessage<'a> {
    Generate { galaxy: Galaxy<'a> },
    Setup { success: bool },
    SearchStar { indexes: Vec<u8> },
}

struct SetupData {
    pub pool: ThreadPool,
    pub game: GameDesc,
    pub rule: Arc<Box<dyn Rule + Send + Sync>>,
}

async fn handle_message(msg: IncomingMessage, current_setup: &mut Option<SetupData>) -> String {
    match msg {
        IncomingMessage::Generate { seed, game } => tokio::task::spawn_blocking(move || {
            let habitable_count = Cell::new(0_i32);
            let galaxy = create_galaxy(seed, &game, &habitable_count);
            serde_json::to_string(&OutgoingMessage::Generate { galaxy }).unwrap()
        })
        .await
        .unwrap(),
        IncomingMessage::Setup {
            concurrency,
            game,
            rule,
        } => {
            *current_setup = Some(SetupData {
                pool: ThreadPoolBuilder::new()
                    .num_threads(concurrency)
                    .build()
                    .unwrap(),
                game,
                rule: Arc::new(transform_rules(rule)),
            });
            serde_json::to_string(&OutgoingMessage::Setup { success: true }).unwrap()
        }
        IncomingMessage::SearchStar { seed, game, rule } => {
            tokio::task::spawn_blocking(move || {
                let transformed_rule = transform_rules(rule);
                let star_indexes = find_stars(seed, &game, &transformed_rule);
                serde_json::to_string(&OutgoingMessage::SearchStar {
                    indexes: (0..64)
                        .filter(|&i| (star_indexes & (1_u64 << i)) != 0)
                        .collect(),
                })
                .unwrap()
            })
            .await
            .unwrap()
        }
    }
}

async fn accept_connection(stream: TcpStream) -> Result<(), tokio_tungstenite::tungstenite::Error> {
    let ws_stream = accept_async(stream)
        .await
        .expect("Error during websocket handshake");
    let (mut write, mut read) = ws_stream.split();

    let mut current_setup = None;
    let (tx, mut rx) = mpsc::channel::<Message>(1000);

    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let _ = write.send(msg).await;
        }
    });

    while let Some(result) = read.next().await {
        let msg = result?;
        match msg {
            Message::Text(text) => {
                let msg: IncomingMessage = serde_json::from_str(&text).unwrap();
                let resp = handle_message(msg, &mut current_setup).await;
                let _ = tx.send(Message::Text(resp.into())).await;
            }
            Message::Binary(bytes) => {
                // println!("Receive search request for {} seeds", size);
                if bytes.len() < 8 {
                    eprintln!("Warning: Received malformed binary packet.");
                    continue;
                } else if current_setup.is_none() {
                    eprintln!("Warning: Received search request before setup.");
                    continue;
                }
                let tx = tx.clone();
                let setup = current_setup.as_ref().unwrap();
                let game = setup.game;
                let rule = Arc::clone(&setup.rule);
                setup.pool.spawn(move || {
                    let mut result = bytes[..4].to_vec();

                    let iter = bytes[4..]
                        .par_chunks_exact(4)
                        .filter(move |chunk| {
                            let array: [u8; 4] = (*chunk).try_into().unwrap();
                            let seed = i32::from_ne_bytes(array);
                            let star_indexes = find_stars(seed, &game, &rule);
                            star_indexes != 0
                        })
                        .flatten()
                        .copied();

                    result.par_extend(iter);

                    let _ = tx.blocking_send(Message::Binary(result.into()));
                });
            }
            _ => {}
        }
    }

    Ok(())
}
