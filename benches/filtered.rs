//! Run with `cargo bench --locked --bench filtered`.
use std::{hint::black_box, time::Instant};

use bifrost::{Config, HnswIndex, Result, SearchHit, vector::cosine_distance};
use chacha20::ChaCha12Rng;
use rand::{RngExt, SeedableRng};

const DIM: usize = 32;
const COUNT: u32 = 4096;
const QUERIES: usize = 128;
const K: usize = 10;

fn vector(rng: &mut ChaCha12Rng) -> [f32; DIM] {
    let mut v = std::array::from_fn(|_| rng.random_range(-1.0_f32..1.0));
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn main() -> Result<()> {
    let mut rng = ChaCha12Rng::seed_from_u64(60);
    let mut index = HnswIndex::new(Config {
        dim: DIM as u16,
        m: 8,
        level_mult: Config::level_mult_for_m(8),
        ef_construction: 100,
        ef_search: 48,
        rng_seed: Some(0x5EED_5EED),
        ..Config::default()
    })?;
    // Model the application's current rows independently of the graph.
    let mut rows = Vec::new();
    for id in 0..COUNT {
        let v = vector(&mut rng);
        index.insert(id, &v)?;
        rows.push(Some(v));
    }
    let mut batch = index.snapshot().begin_batch();
    for (id, row) in rows.iter_mut().enumerate() {
        if id % 11 == 0 {
            assert!(batch.remove(id as u32)?);
            *row = None;
        } else if id % 7 == 0 {
            let v = vector(&mut rng);
            batch.upsert(id as u32, &v)?;
            *row = Some(v);
        }
    }
    let snapshot = batch.finish()?;
    drop(index);
    assert_eq!(snapshot.len(), rows.iter().flatten().count());
    println!(
        "live={} physical={} k={K} queries={QUERIES}",
        snapshot.len(),
        snapshot.graph().node_count()
    );
    let queries: Vec<_> = (0..QUERIES).map(|_| vector(&mut rng)).collect();
    println!("allow_pct recall mean_hits fallback_count p50_us p95_us");
    for rate in [10000, 5000, 1000, 100, 25, 10] {
        // Repeat the same query masks at successively lower thresholds.
        let mut masks = ChaCha12Rng::seed_from_u64(61);
        let mut elapsed = Vec::new();
        let (mut recalled, mut returned, mut scans) = (0, 0, 0);
        for query in &queries {
            let mask: Vec<_> = (0..COUNT)
                .map(|_| masks.random_range(0..10000) < rate)
                .collect();
            let allow = |id: u32| mask[id as usize];
            let start = Instant::now();
            let result = snapshot.search_filtered_with_stats(black_box(query), K, allow)?;
            elapsed.push(start.elapsed().as_secs_f64() * 1e6);

            let mut exact = Vec::new();
            for (id, row) in rows.iter().enumerate() {
                if let Some(v) = row.as_ref().filter(|_| mask[id]) {
                    exact.push(SearchHit {
                        id: id as u32,
                        distance: cosine_distance(v, query)?,
                    });
                }
            }
            exact.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
            let mut previous = None;
            for hit in &result.hits {
                let rank = exact
                    .iter()
                    .position(|target| target == hit)
                    .expect("eligible ID with current distance");
                assert!(
                    previous.is_none_or(|last| last < rank),
                    "duplicate or misordered hit"
                );
                previous = Some(rank);
                recalled += usize::from(rank < K);
            }
            exact.truncate(K);
            assert_eq!(result.hits.len(), exact.len());
            if result.used_fallback {
                assert_eq!(result.hits, exact);
                scans += 1;
            }
            returned += result.hits.len();
        }
        elapsed.sort_unstable_by(f64::total_cmp);
        println!(
            "{:.2} {:.4} {:.3} {scans} {:.1} {:.1}",
            rate as f64 / 100.0,
            recalled as f64 / returned as f64,
            returned as f64 / QUERIES as f64,
            elapsed[QUERIES / 2],
            elapsed[QUERIES * 95 / 100]
        );
    }
    Ok(())
}
