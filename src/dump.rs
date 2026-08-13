#![cfg(not(target_arch = "wasm32"))]

//! Full-detail galaxy database dump: `dsp_seed dump --star-count N --range a:b
//! --out-dir DIR [--resume] [--threads N]`.
//!
//! Generates every galaxy in the range with ACTUAL veins on every planet and
//! appends three tab-separated streams for `LOAD DATA INFILE`:
//!   galaxies.tsv  one row per seed (aggregates)
//!   stars.tsv     one row per star
//!   planets.tsv   one row per planet
//! Star names are omitted (regenerable from the seed). Resource multiplier is
//! fixed at 1.0. A progress sidecar makes interrupted dumps resumable.

use std::cell::Cell;
use std::fs;
use std::io::Write;
use std::time::Instant;

use rayon::prelude::*;

use crate::data::enums::{StarType, VeinType};
use crate::data::game_desc::GameDesc;
use crate::worldgen::galaxy_gen::create_galaxy_unnamed;

const CHUNK: i32 = 2048;

pub const VEINS: [VeinType; 14] = [
    VeinType::Iron,
    VeinType::Copper,
    VeinType::Silicium,
    VeinType::Titanium,
    VeinType::Stone,
    VeinType::Coal,
    VeinType::Oil,
    VeinType::Fireice,
    VeinType::Diamond,
    VeinType::Fractal,
    VeinType::Crysrub,
    VeinType::Grat,
    VeinType::Bamboo,
    VeinType::Mag,
];

struct SeedRows {
    galaxy: String,
    stars: String,
    planets: String,
}

fn dump_seed(seed: i32, game: &GameDesc) -> SeedRows {
    let habitable_count = Cell::new(0_i32);
    let galaxy = create_galaxy_unnamed(seed, game, &habitable_count);

    let mut stars_out = String::with_capacity(8192);
    let mut planets_out = String::with_capacity(16384);

    let mut type_counts = [0_u32; 5]; // MainSeq, Giant, WhiteDwarf, Neutron, BlackHole
    let mut spectr_counts = [0_u32; 8]; // M K G F A B O X
    let mut galaxy_veins = [0_u64; 14];
    let mut total_planets = 0_u32;
    let mut total_gas_giants = 0_u32;
    let mut total_tidal = 0_u32;
    let mut min_bh_dist = f64::NAN;
    let mut min_ns_dist = f64::NAN;

    for sp in galaxy.stars.iter() {
        let star = &sp.star;
        let planets = sp.get_planets();
        let birth_dist = star.position.magnitude();

        let star_type = match star.star_type {
            StarType::MainSeqStar => 0_u8,
            StarType::GiantStar => 1,
            StarType::WhiteDwarf => 2,
            StarType::NeutronStar => 3,
            StarType::BlackHole => 4,
        };
        type_counts[star_type as usize] += 1;
        // SpectrType discriminants are M=-4..X=3 (game values); stored raw,
        // counted via +4 shift → indices M=0,K=1,G=2,F=3,A=4,B=5,O=6,X=7.
        let spectr = star.get_spectr() as i32;
        let spectr_idx = spectr + 4;
        if (0..8).contains(&spectr_idx) {
            spectr_counts[spectr_idx as usize] += 1;
        }
        if star.star_type == StarType::BlackHole
            && (min_bh_dist.is_nan() || birth_dist < min_bh_dist)
        {
            min_bh_dist = birth_dist;
        }
        if star.star_type == StarType::NeutronStar
            && (min_ns_dist.is_nan() || birth_dist < min_ns_dist)
        {
            min_ns_dist = birth_dist;
        }

        let mut gas_giants = 0_u32;
        let mut satellites = 0_u32;
        let mut tidal = 0_u32;
        let mut in_dyson = 0_u32;
        let dyson_radius = star.get_dyson_radius();

        for planet in planets.iter() {
            if planet.is_gas_giant() {
                gas_giants += 1;
            }
            if planet.orbit_around.borrow().is_some() {
                satellites += 1;
            }
            if planet.is_tidal_locked() {
                tidal += 1;
            }
            if !planet.is_gas_giant()
                && planet.get_sun_distance() * 40000.0 < dyson_radius as f32
            {
                in_dyson += 1;
            }
        }
        total_planets += planets.len() as u32;
        total_gas_giants += gas_giants;
        total_tidal += tidal;

        // per-star actual vein totals
        let mut star_veins = [0_u32; 14];
        for (vi, vt) in VEINS.iter().enumerate() {
            let amount = sp.get_actual_vein(vt) as u32;
            star_veins[vi] = amount;
            galaxy_veins[vi] += amount as u64;
        }

        // stars.tsv row
        stars_out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            game.star_count,
            seed,
            star.index,
            star_type,
            spectr,
            star.get_luminosity(),
            star.get_radius(),
            star.get_mass(),
            star.get_age(),
            star.get_temperature(),
            star.position.0,
            star.position.1,
            star.position.2,
            birth_dist,
            dyson_radius,
            star.get_habitable_radius(),
            star.get_light_balance_radius(),
            star.get_resource_coef(),
            star.get_max_hive_count(),
            star.get_initial_hive_count(),
            planets.len(),
            gas_giants,
            tidal
        ));
        stars_out.push_str(&format!("\t{}\t{}", satellites, in_dyson));
        for v in star_veins {
            stars_out.push_str(&format!("\t{}", v));
        }
        stars_out.push('\n');

        // planets.tsv rows
        for planet in planets.iter() {
            let theme = planet.get_theme();
            let gases = planet.get_gases();
            let mut planet_veins = [0_u32; 14];
            if !planet.is_gas_giant() {
                for vein in planet.get_actual_veins() {
                    let vi = vein.vein_type as usize;
                    if (1..=14).contains(&vi) {
                        planet_veins[vi - 1] += vein.amount as u32;
                    }
                }
            }
            let orbit_around = planet
                .orbit_around
                .borrow()
                .map(|p| p.index as i32)
                .unwrap_or(-1);
            planets_out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                game.star_count,
                seed,
                star.index,
                planet.index,
                theme.id,
                planet.get_algo_id(),
                *planet.get_type() as i32,
                planet.is_gas_giant() as u8,
                orbit_around,
                planet.orbit_index,
                planet.get_orbital_radius(),
                planet.get_sun_distance(),
                planet.get_orbital_period(),
                planet.get_rotation_period(),
                planet.is_tidal_locked() as u8,
                planet.get_eligible_for_resonance() as u8,
                planet.get_obliquity(),
                theme.water_item_id
            ));
            for gi in 0..3 {
                match gases.get(gi) {
                    Some((item, rate)) => {
                        planets_out.push_str(&format!("\t{}\t{}", item, rate))
                    }
                    None => planets_out.push_str("\t0\t0"),
                }
            }
            for v in planet_veins {
                planets_out.push_str(&format!("\t{}", v));
            }
            planets_out.push('\n');
        }
    }

    let mut galaxy_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        game.star_count,
        seed,
        type_counts[4],
        type_counts[3],
        type_counts[2],
        type_counts[1],
        spectr_counts[6], // O
        spectr_counts[5], // B
        spectr_counts[4], // A
        spectr_counts[3], // F
        spectr_counts[2], // G
        spectr_counts[1], // K
        spectr_counts[0], // M
        total_planets,
        total_gas_giants,
        total_tidal,
        habitable_count.get(),
        if min_bh_dist.is_nan() { -1.0 } else { min_bh_dist },
        if min_ns_dist.is_nan() { -1.0 } else { min_ns_dist },
    );
    for v in galaxy_veins {
        galaxy_row.push_str(&format!("\t{}", v));
    }
    galaxy_row.push('\n');

    SeedRows {
        galaxy: galaxy_row,
        stars: stars_out,
        planets: planets_out,
    }
}

pub const USAGE: &str = "\
Usage: dsp_seed dump --star-count <n> --range <start:end> --out-dir <dir>
       [--threads <n>] [--resume]
";

pub fn run(argv: &[String]) -> Result<(), String> {
    let mut star_count = 64_usize;
    let mut range = (0_i32, 0_i32);
    let mut out_dir = String::new();
    let mut threads = 0_usize;
    let mut resume = false;

    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        let mut value = |name: &str| {
            it.next()
                .map(|s| s.to_string())
                .ok_or_else(|| format!("{} requires a value", name))
        };
        match flag.as_str() {
            "--star-count" => {
                star_count = value("--star-count")?
                    .parse()
                    .map_err(|e| format!("--star-count: {}", e))?
            }
            "--range" => {
                let v = value("--range")?;
                let (a, b) = v
                    .split_once(':')
                    .ok_or_else(|| "--range must be start:end".to_string())?;
                range = (
                    a.parse().map_err(|e| format!("--range: {}", e))?,
                    b.parse().map_err(|e| format!("--range: {}", e))?,
                );
            }
            "--out-dir" => out_dir = value("--out-dir")?,
            "--threads" => {
                threads = value("--threads")?
                    .parse()
                    .map_err(|e| format!("--threads: {}", e))?
            }
            "--resume" => resume = true,
            other => return Err(format!("unknown option {}", other)),
        }
    }
    if out_dir.is_empty() || range.1 <= range.0 {
        return Err("--out-dir and a valid --range are required".to_string());
    }
    if !(32..=64).contains(&star_count) {
        return Err("--star-count must be in 32..=64 (vanilla generator range)".to_string());
    }

    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| format!("thread pool: {}", e))?;
    }

    fs::create_dir_all(&out_dir).map_err(|e| format!("creating {}: {}", out_dir, e))?;
    let progress_path = format!("{}/progress", out_dir);
    let mut start = range.0;
    if resume {
        if let Ok(text) = fs::read_to_string(&progress_path) {
            let resumed: i32 = text
                .trim()
                .parse()
                .map_err(|e| format!("parsing {}: {}", progress_path, e))?;
            if resumed >= range.1 {
                eprintln!("Nothing to resume: range already complete.");
                return Ok(());
            }
            start = resumed.max(start);
            eprintln!("Resuming from seed {}.", start);
        }
    }

    let game = GameDesc {
        star_count,
        resource_multiplier: 1.0,
        hive_initial_colonize: 1.0,
        hive_max_density: 1.0,
        use_actual_veins: true,
    };

    let open = |name: &str| {
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}/{}", out_dir, name))
            .map_err(|e| format!("opening {}/{}: {}", out_dir, name, e))
    };
    let mut galaxies_f = open("galaxies.tsv")?;
    let mut stars_f = open("stars.tsv")?;
    let mut planets_f = open("planets.tsv")?;

    let begun = Instant::now();
    let total = (range.1 - start) as i64;
    let mut done = 0_i64;
    let mut last_report = Instant::now();

    let mut chunk_start = start;
    while chunk_start < range.1 {
        let chunk_end = (chunk_start + CHUNK).min(range.1);
        let rows: Vec<SeedRows> = (chunk_start..chunk_end)
            .into_par_iter()
            .map(|seed| dump_seed(seed, &game))
            .collect();

        let mut g = String::new();
        let mut s = String::new();
        let mut p = String::new();
        for r in rows {
            g.push_str(&r.galaxy);
            s.push_str(&r.stars);
            p.push_str(&r.planets);
        }
        galaxies_f
            .write_all(g.as_bytes())
            .and_then(|_| stars_f.write_all(s.as_bytes()))
            .and_then(|_| planets_f.write_all(p.as_bytes()))
            .and_then(|_| galaxies_f.flush())
            .and_then(|_| stars_f.flush())
            .and_then(|_| planets_f.flush())
            .map_err(|e| format!("writing dump: {}", e))?;
        fs::write(&progress_path, chunk_end.to_string())
            .map_err(|e| format!("writing {}: {}", progress_path, e))?;

        done += (chunk_end - chunk_start) as i64;
        chunk_start = chunk_end;
        if last_report.elapsed().as_secs() >= 5 || chunk_start >= range.1 {
            let rate = (done as f64) / begun.elapsed().as_secs_f64();
            eprintln!(
                "seed {:>9} | {:>5.1}% | {:>7.1} seeds/s | ETA {:.0}s",
                chunk_start,
                (done as f64) * 100.0 / (total as f64),
                rate,
                ((total - done) as f64) / rate
            );
            last_report = Instant::now();
        }
    }

    println!(
        "Dumped {} seeds (star_count {}) in {:.0}s -> {}/",
        total,
        star_count,
        begun.elapsed().as_secs_f64(),
        out_dir
    );
    Ok(())
}
