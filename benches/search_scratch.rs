//! Run with `cargo bench --locked --bench search_scratch` in a single process.
use std::{alloc::System, hint::black_box, time::Instant};

use bifrost::{Config, HnswIndex, LoadedHnsw, Result, SearchScratch};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn vector(id: u32) -> [f32; 32] {
    let mut seed = u64::from(id) + 1;
    let mut v = [0.0_f32; 32];
    for x in &mut v {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        *x = (seed >> 32) as i32 as f32 / i32::MAX as f32;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn measure(
    label: &str,
    reusable: bool,
    queries: &[[f32; 32]],
    mut search: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    for (phase, rounds) in [("warmup", 1), ("steady", 16)] {
        let region = Region::new(ALLOC);
        let start = Instant::now();
        for _ in 0..rounds {
            for query in queries {
                search(black_box(query))?;
            }
        }
        let elapsed = start.elapsed();
        let stats = region.change();
        let n = (rounds * queries.len()) as f64;
        println!(
            "{label} {phase} {:.3} {:.3} {:.2} {:.2}",
            stats.allocations as f64 / n,
            stats.reallocations as f64 / n,
            stats.bytes_allocated as f64 / n,
            elapsed.as_secs_f64() * 1e6 / n
        );
        if phase == "steady" && reusable {
            assert_eq!(stats.allocations + stats.reallocations, 0);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut index = HnswIndex::new(Config {
        dim: 32,
        m: 8,
        level_mult: Config::level_mult_for_m(8),
        ef_construction: 100,
        ef_search: 48,
        rng_seed: Some(63),
        ..Config::default()
    })?;
    for id in 0..4096 {
        index.insert(u64::from(id), &vector(id))?;
    }
    let queries: Vec<_> = (4096..4224).map(vector).collect();
    let path = std::env::temp_dir().join(format!("bifrost-scratch-{}.hnsw", std::process::id()));
    index.save(&path)?;
    let mapped = LoadedHnsw::open(&path)?;
    println!("reader api phase allocs/q reallocs/q bytes/q us/q");
    macro_rules! compare {
        ($reader:ident) => {{
            measure(
                concat!(stringify!($reader), " search"),
                false,
                &queries,
                |q| {
                    black_box($reader.search(q, 10)?);
                    Ok(())
                },
            )?;
            let mut scratch = SearchScratch::default();
            let mut hits = Vec::new();
            measure(
                concat!(stringify!($reader), " search_into"),
                true,
                &queries,
                |q| {
                    $reader.search_into(q, 10, &mut scratch, &mut hits)?;
                    black_box(&hits);
                    Ok(())
                },
            )?;
        }};
    }
    compare!(index);
    compare!(mapped);
    drop(mapped);
    std::fs::remove_file(path)?;
    Ok(())
}
