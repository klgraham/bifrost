//! Synthetic compaction probe. See docs/snapshots.md for the workload and
//! how to measure process peak RSS without including the compiler.
use std::{
    alloc::System,
    hint::black_box,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use bifrost::{Config, HnswBatch, HnswIndex, HnswSnapshot, Result};
use chacha20::ChaCha12Rng;
use rand::{RngExt, SeedableRng};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

const LIVE: u32 = 4096;
const WARMUP: u32 = 1024;
const BUDGET: usize = 16;
const STEPS: usize = (LIVE as usize).div_ceil(BUDGET);
const COMMITS_PER_STEP: usize = 4;
type Vector = [f32; 32];

fn vector(seed: u32) -> Vector {
    let mut rng = ChaCha12Rng::seed_from_u64(seed.into());
    let mut v: Vector = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

// The live IDs before commit i are i..i+LIVE.
fn edit(batch: &mut HnswBatch, i: u32, new: &Vector, replacement: &Vector) -> Result<()> {
    assert!(batch.remove(i)?);
    batch.insert(i + LIVE, new)?;
    batch.upsert(i + LIVE / 2, replacement)
}

fn source() -> Result<HnswSnapshot> {
    let mut batch = HnswIndex::new(Config {
        dim: 32,
        m: 8,
        level_mult: Config::level_mult_for_m(8),
        ef_construction: 100,
        ef_search: 48,
        rng_seed: Some(61),
        ..Config::default()
    })?
    .snapshot()
    .begin_batch();
    for id in 0..LIVE {
        batch.insert(id, &vector(id))?;
    }
    for i in 0..WARMUP {
        edit(&mut batch, i, &vector(i + LIVE), &vector(i + 100_000))?;
    }
    let snapshot = batch.finish()?;
    assert_eq!(snapshot.len(), LIVE as usize);
    assert_eq!(snapshot.retired_len(), (2 * WARMUP) as usize);
    Ok(snapshot)
}

// Keep the process-wide allocator measurements free of other threads,
// timing sample buffers and console output.
fn retention() -> Result<()> {
    let region = Region::new(ALLOC);
    let live_bytes = || {
        let stats = region.change();
        stats.bytes_allocated - stats.bytes_deallocated
    };
    let reader = source()?;
    let original = live_bytes();
    let mut work = reader.begin_compaction();
    let mut high = original;
    let candidate = loop {
        let result = work.step(BUDGET)?;
        high = high.max(live_bytes());
        if let Some(done) = result {
            break done;
        }
    };
    drop(work);
    let pinned = live_bytes();
    let start = Instant::now();
    drop(reader);
    let release = start.elapsed();
    let after = live_bytes();
    assert!(after < original && original < pinned);
    assert_eq!(candidate.len(), LIVE as usize);
    assert_eq!(candidate.retired_len(), 0);
    println!(
        "source_B={original} step_boundary_high_B={high} pinned_B={pinned} after_B={after} freed_B={} reader_drop_us={:.1}",
        pinned - after,
        release.as_secs_f64() * 1e6
    );
    Ok(())
}

fn report(name: &str, samples: &mut [Duration]) {
    samples.sort_unstable();
    let us = |p: usize| samples[(samples.len() * p).div_ceil(100) - 1].as_secs_f64() * 1e6;
    println!(
        "{name} n={} p50_us={:.1} p99_us={:.1}",
        samples.len(),
        us(50),
        us(99)
    );
}

fn ordinary_inserts(base: &HnswSnapshot) -> Result<()> {
    let input: [_; 128] = std::array::from_fn(|i| vector(200_000 + i as u32));
    let mut samples = [Duration::ZERO; 21];
    for sample in &mut samples {
        let start = Instant::now();
        let mut batch = base.begin_batch();
        for (i, v) in input.iter().enumerate() {
            batch.insert(200_000 + i as u32, v)?;
        }
        let candidate = batch.finish()?;
        *sample = start.elapsed();
        assert_eq!(candidate.len(), base.len() + input.len());
    }
    report("insert_128", &mut samples);
    Ok(())
}

fn foreground(base: &HnswSnapshot, label: &str, mut start_step: impl FnMut()) -> Result<()> {
    let mut current = base.clone();
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for step in 0..STEPS {
        start_step();
        for offset in 0..COMMITS_PER_STEP {
            let i = WARMUP + (step * COMMITS_PER_STEP + offset) as u32;
            let query = vector(300_000 + i);
            let start = Instant::now();
            let hits = current.search(black_box(&query), 10)?;
            reads.push(start.elapsed());
            assert_eq!(hits.len(), 10);

            let new = vector(i + LIVE);
            let replacement = vector(i + 100_000);
            let start = Instant::now();
            let mut batch = current.begin_batch();
            edit(&mut batch, i, &new, &replacement)?;
            current = batch.finish()?;
            writes.push(start.elapsed());
        }
    }
    assert_eq!(current.len(), base.len());
    assert_eq!(current.retired_len(), base.retired_len() + 2 * writes.len());
    report(&format!("{label}_query"), &mut reads);
    report(&format!("{label}_commit"), &mut writes);
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "live={LIVE} retired={} budget={BUDGET} steps={STEPS}",
        2 * WARMUP
    );
    retention()?;
    if std::env::args().any(|arg| arg == "--memory-only") {
        return Ok(());
    }

    let base = source()?;
    ordinary_inserts(&base)?;
    foreground(&base, "alone", || {})?;
    // Rendezvous before each group, outside the timers. Neither thread can
    // run the entire workload before the other has started.
    let (start, ready) = mpsc::sync_channel(0);
    let mut work = base.begin_compaction();
    let worker = thread::spawn(move || -> Result<_> {
        let mut times = Vec::with_capacity(STEPS);
        for _ in ready {
            let before = work.remaining();
            let start = Instant::now();
            let result = work.step(BUDGET)?;
            times.push(start.elapsed());
            assert_eq!(work.remaining(), before.saturating_sub(BUDGET));
            if let Some(done) = result {
                assert_eq!(done.len(), LIVE as usize);
                assert_eq!(done.retired_len(), 0);
                // This candidate is stale. Discard it outside the timer.
                return Ok(times);
            }
        }
        panic!("worker stopped early")
    });
    foreground(&base, "concurrent", || start.send(()).unwrap())?;
    drop(start);
    let mut times = worker.join().unwrap()?;
    assert_eq!(times.len(), STEPS);
    report("compaction_step", &mut times);
    Ok(())
}
