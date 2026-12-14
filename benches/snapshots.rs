//! Run with `cargo bench --locked --bench snapshots`. One process, one thread.
use std::{alloc::System, hint::black_box, mem::size_of_val, ptr, time::Instant};

use bifrost::{Config, HnswBatch, HnswIndex, HnswSnapshot};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

const BATCH: u32 = 128;
const GROUP: u32 = 64;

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

#[derive(Default)]
struct Changes {
    nodes: usize,
    lists: usize,
    groups_l0: usize,
    detached: usize,
    copied_bytes: usize,
    group_bytes: usize,
}

// Both versions are live. A different buffer for a nonempty old list means
// first-write copy-on-write detached it. Count that payload once even when
// several inserts rewrite it. Net changes are a separate, value-based count.
fn compare(before: &HnswSnapshot, after: &HnswSnapshot) -> Changes {
    let mut changes = Changes::default();
    let count = before.graph().node_count();
    let mut changed = vec![false; before.len()];
    for level in 0..before.layer_count() {
        for start in (0..count).step_by(GROUP as usize) {
            let mut group_size = 0;
            let mut touched = false;
            let mut modified = false;
            for node in start..(start + GROUP).min(count) {
                let old = before.edges(level, node);
                let new = after.edges(level, node);
                group_size += size_of_val(old);
                if !ptr::eq(old, new) {
                    changes.detached += 1;
                    changes.copied_bytes += size_of_val(old);
                    touched = true;
                }
                if old != new {
                    changes.lists += 1;
                    changed[node as usize] = true;
                    modified = true;
                }
            }
            if touched {
                changes.group_bytes += group_size;
            }
            if level == 0 && modified {
                changes.groups_l0 += 1;
            }
        }
    }
    changes.nodes = changed.into_iter().filter(|&v| v).count();
    changes
}

fn top10_ns(snapshot: &HnswSnapshot) -> u128 {
    let mut samples: [_; 257] = std::array::from_fn(|i| {
        let query = vector(100_000 + i as u32);
        let start = Instant::now();
        let hits = snapshot.search(black_box(&query), 10).unwrap();
        let elapsed = start.elapsed().as_nanos();
        assert_eq!(black_box(hits).len(), 10);
        elapsed
    });
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn base_index(count: u32) -> HnswIndex {
    let mut index = HnswIndex::new(Config {
        dim: 32,
        m: 16,
        ef_construction: 200,
        ef_search: 100,
        max_level: 16,
        level_mult: 0.5,
        rng_seed: Some(0x5EED_5EED),
        check_vectors: false,
    })
    .unwrap();
    for id in 0..count {
        index.insert(u64::from(id), &vector(id)).unwrap();
    }

    index
}

fn batch_us(
    mut fork: impl FnMut() -> HnswBatch,
    count: u32,
    input: &[[f32; 32]],
) -> (u128, HnswSnapshot) {
    let mut samples = [0; 5];
    let mut candidate = None;
    for sample in &mut samples {
        drop(candidate.take());
        let mut batch = fork();
        let start = Instant::now();
        for (i, v) in input.iter().enumerate() {
            batch.insert(u64::from(count) + i as u64, v).unwrap();
        }
        let after = batch.finish().unwrap();
        *sample = start.elapsed().as_micros();
        assert_eq!(after.len(), (count + BATCH) as usize);
        candidate = Some(after);
    }
    samples.sort_unstable();
    (samples[2], candidate.unwrap())
}

fn measure(count: u32) {
    let region = Region::new(ALLOC);
    let live = || {
        let stats = region.change();
        stats.bytes_allocated - stats.bytes_deallocated
    };
    let index = base_index(count);
    let capture = Region::new(ALLOC);
    let before = index.snapshot();
    drop(black_box(before.clone()).begin_batch());
    assert_eq!(
        capture.change().bytes_allocated,
        0,
        "capture, clone and fork must share roots"
    );
    drop(index);
    let base_bytes = live();

    let input: [_; BATCH as usize] = std::array::from_fn(|i| vector(count + i as u32));
    let (pinned_us, after) = batch_us(|| before.begin_batch(), count, &input);
    let pinned_bytes = live();
    let changes = compare(&before, &after);
    let old_ns = top10_ns(&before);
    let new_ns = top10_ns(&after);
    drop(before);
    let after_bytes = live();
    let released_ns = top10_ns(&after);
    assert!(pinned_bytes > after_bytes);
    assert!(changes.copied_bytes < changes.group_bytes);
    if count == 8192 {
        assert!(
            pinned_bytes - base_bytes < base_bytes / 2,
            "candidate duplicated too much of the base"
        );
    }
    drop(after);
    // Rebuild outside the timer so each run starts from an identical base
    // with no surviving reader, including the original mutable writer.
    let (exclusive_us, _) = batch_us(|| base_index(count).snapshot().begin_batch(), count, &input);
    println!(
        "{count},{},{},{},{},{},{},{pinned_us},{exclusive_us},{old_ns},{new_ns},{released_ns},{base_bytes},{pinned_bytes},{after_bytes}",
        changes.nodes,
        changes.lists,
        changes.groups_l0,
        changes.detached,
        changes.copied_bytes,
        changes.group_bytes
    );
}

// Retained bytes alone would miss rebuilding a temporary graph and dropping
// it. Count every allocation on either side of the batch bitmap limit,
// including a batch which crosses it on the second insert.
fn guard_batch_allocations() {
    let mut index = HnswIndex::new(Config {
        dim: 2,
        m: 1,
        ef_construction: 1,
        level_mult: 1.0,
        rng_seed: Some(42),
        ..Config::default()
    })
    .unwrap();
    for count in [65_535, 65_536] {
        for id in index.len() as u64..count {
            index.insert(id, &[1.0, 0.0]).unwrap();
        }
        let region = Region::new(ALLOC);
        let base = index.snapshot();
        let mut batch = base.begin_batch();
        assert_eq!(region.change().bytes_allocated, 0);
        batch.insert(count, &[0.0, 1.0]).unwrap();
        let first = region.change().bytes_allocated;
        batch.insert(count + 1, &[0.0, 1.0]).unwrap();
        let after = batch.finish().unwrap();
        let total = region.change().bytes_allocated;
        assert!(
            total < 64 * 1024,
            "two inserts at {count} nodes allocated {total} bytes"
        );
        assert_eq!(base.len() + 2, after.len());
        eprintln!("{count} nodes: {first} bytes for one insert, {total} for two");
    }
}

fn main() {
    println!(
        "base,changed_nodes,changed_lists,groups_l0,detached_lists,copied_B,group64_B,pinned_batch_us,exclusive_batch_us,old_top10_ns,new_top10_ns,released_top10_ns,base_B,pinned_B,released_B"
    );
    for count in [1024, 2048, 4096, 8192] {
        measure(count);
    }
    guard_batch_allocations();
}
