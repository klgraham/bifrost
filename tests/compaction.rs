use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, mpsc},
    thread,
};

use bifrost::{Config, HnswIndex, HnswSnapshot, Result, vector::cosine_distance};
use chacha20::ChaCha12Rng;
use rand::{RngExt, SeedableRng};

const EAST: [f32; 2] = [1., 0.];
const NORTH: [f32; 2] = [0., 1.];
const WEST: [f32; 2] = [-1., 0.];

fn base() -> Result<HnswSnapshot> {
    let mut index = HnswIndex::new(Config {
        dim: 2,
        rng_seed: Some(61),
        level_mult: 1.0,
        ..Config::default()
    })?;
    index.insert(8, &NORTH)?;
    index.insert(0, &EAST)?;
    index.insert(u64::MAX, &WEST)?;
    assert_eq!(index.entry_point(), Some(0));
    let mut batch = index.snapshot().begin_batch();
    batch.remove(8)?;
    batch.upsert(0, &NORTH)?;
    batch.upsert(0, &EAST)?;
    batch.insert(42, &NORTH)?;
    batch.finish()
}

fn check_graph(snapshot: &HnswSnapshot) {
    let count = snapshot.graph().node_count();
    assert_eq!(count as usize, snapshot.len());
    assert_eq!(snapshot.retired_len(), 0);
    if count == 0 {
        assert_eq!(snapshot.entry_point(), None);
        assert_eq!(snapshot.entry_level(), 0);
        assert_eq!(snapshot.layer_count(), 0);
        return;
    }
    let entry = snapshot.node(snapshot.entry_point().unwrap()).unwrap();
    assert_eq!(entry.level, snapshot.entry_level());
    assert_eq!(entry.level + 1, snapshot.layer_count());
    for node in 0..count {
        let meta = snapshot.node(node).unwrap();
        assert!(meta.level <= entry.level);
        assert_eq!(meta.vector_offset, node * u32::from(snapshot.config().dim));
        for level in 0..=meta.level {
            let edges = snapshot.edges(level, node);
            assert!(edges.len() <= snapshot.config().max_degree(level));
            assert!(edges.windows(2).all(|pair| pair[0] < pair[1]));
            for &neighbor in edges {
                assert_ne!(neighbor, node);
                assert!(snapshot.node(neighbor).unwrap().level >= level);
            }
        }
    }
}

#[test]
fn steps_are_bounded_and_cancellable_even_with_a_removed_entry() -> Result<()> {
    let source = base()?;
    let hits = source.search(&EAST, 3)?;
    assert_eq!(
        source
            .node(source.entry_point().unwrap())
            .unwrap()
            .external_id,
        8
    );
    assert_eq!((source.len(), source.retired_len()), (3, 3));
    let mut cancelled = source.begin_compaction();
    assert!(cancelled.step(2)?.is_none());
    assert_eq!(cancelled.remaining(), 1);
    drop(cancelled);
    assert_eq!(source.search(&EAST, 3)?, hits);

    let mut job = source.begin_compaction();
    for remaining in [3, 2] {
        assert!(job.step(0)?.is_none());
        assert_eq!(job.remaining(), remaining);
        assert!(job.step(1)?.is_none());
        assert_eq!(job.remaining(), remaining - 1);
    }
    let compact = job.step(usize::MAX)?.unwrap();
    assert_eq!(job.remaining(), 0);
    assert_eq!(job.step(0)?.unwrap().search(&EAST, 3)?, hits);
    assert_eq!(compact.config(), source.config());
    assert_eq!(compact.search(&EAST, 3)?, hits);
    check_graph(&compact);
    assert_eq!(source.retired_len(), 3);

    let mut again = compact.begin_compaction();
    assert_eq!(again.remaining(), 0);
    let unchanged = again.step(0)?.unwrap();
    assert!(std::ptr::eq(compact.edges(0, 0), unchanged.edges(0, 0)));
    let mut changes = unchanged.begin_batch();
    changes.upsert(0, &WEST)?;
    let repeated = changes.finish()?.begin_compaction().step(3)?.unwrap();
    check_graph(&repeated);
    assert_eq!(repeated.search(&EAST, 1)?[0].id, 42);
    Ok(())
}

#[test]
fn retiring_every_node_clears_the_entry_and_allows_reinsertion() -> Result<()> {
    let mut batch = base()?.begin_batch();
    for id in [0, 42, u64::MAX] {
        assert!(batch.remove(id)?);
    }
    let source = batch.finish()?;
    assert!(source.entry_point().is_some());
    assert_eq!(source.retired_len(), 6);
    let empty = source.begin_compaction().step(0)?.unwrap();
    check_graph(&empty);
    check_graph(&empty.begin_compaction().step(0)?.unwrap());
    let mut batch = empty.begin_batch();
    batch.insert(42, &EAST)?;
    let live = batch.finish()?;
    check_graph(&live);
    assert_eq!(live.search(&EAST, 1)?[0].id, 42);
    Ok(())
}

#[test]
fn stale_worker_retries_without_losing_a_concurrent_commit() -> Result<()> {
    let reader = Arc::new(base()?);
    let old = reader.search(&EAST, 3)?;
    let published = Arc::new(Mutex::new(reader.clone()));
    let (started, wait_for_start) = mpsc::sync_channel(0);
    let (committed, wait_for_commit) = mpsc::sync_channel(0);
    let slot = published.clone();
    let worker = thread::spawn(move || -> Result<usize> {
        for attempt in 1..=2 {
            let base = Arc::clone(&slot.lock().unwrap());
            let mut job = base.begin_compaction();
            assert!(job.step(1)?.is_none());
            if attempt == 1 {
                started.send(()).unwrap();
                wait_for_commit.recv().unwrap();
            }
            let candidate = job.step(2)?.unwrap();
            let mut current = slot.lock().unwrap();
            if Arc::ptr_eq(&base, &current) {
                *current = Arc::new(candidate);
                return Ok(attempt);
            }
            assert_eq!(current.len(), candidate.len()); // Counts cannot detect this race.
        }
        panic!("second attempt must publish");
    });
    wait_for_start.recv().unwrap();
    let mut batch = reader.begin_batch();
    batch.insert(99, &EAST)?;
    batch.remove(42)?;
    batch.upsert(0, &NORTH)?;
    *published.lock().unwrap() = Arc::new(batch.finish()?);
    committed.send(()).unwrap();
    assert_eq!(worker.join().unwrap()?, 2);
    let current = published.lock().unwrap();
    check_graph(&current);
    let hits = current.search(&EAST, 3)?;
    assert_eq!(
        hits.iter().map(|hit| hit.id).collect::<Vec<_>>(),
        [99, 0, u64::MAX]
    );
    assert_eq!(hits[1].distance, 1.);
    assert_eq!(reader.search(&EAST, 3)?, old);
    assert_eq!(reader.retired_len(), 3);
    Ok(())
}

#[test]
fn recall_at_ten_tracks_fresh_construction_against_brute_force() -> Result<()> {
    const DIM: usize = 24;
    const QUERIES: usize = 64;
    let mut rng = ChaCha12Rng::seed_from_u64(61);
    let mut vector = || {
        let mut v: [f32; DIM] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        v
    };
    let config = Config {
        dim: DIM as u16,
        m: 8,
        level_mult: Config::level_mult_for_m(8),
        ef_construction: 80,
        ef_search: 32,
        rng_seed: Some(0x5EED),
        ..Config::default()
    };
    let mut rows = BTreeMap::new();
    let mut index = HnswIndex::new(config)?;
    for i in 0..768 {
        let id = 100_000 - 97 * i;
        let v = vector();
        index.insert(id, &v)?;
        rows.insert(id, v);
    }
    let mut changes = index.snapshot().begin_batch();
    for id in rows.keys().copied().collect::<Vec<_>>() {
        if id % 5 == 0 {
            changes.remove(id)?;
            rows.remove(&id);
        } else if id % 3 == 0 {
            let v = vector();
            changes.upsert(id, &v)?;
            rows.insert(id, v);
        }
    }
    let source = changes.finish()?;
    assert_eq!(source.len(), rows.len());
    let mut job = source.begin_compaction();
    let compact = loop {
        let before = job.remaining();
        let result = job.step(13)?;
        assert_eq!(job.remaining(), before.saturating_sub(13));
        if let Some(done) = result {
            break done;
        }
    };
    check_graph(&compact);
    assert_eq!(compact.len(), rows.len());
    let mut fresh = HnswIndex::new(config)?;
    for (&id, v) in rows.iter().rev() {
        fresh.insert(id, v)?;
    }
    let mut ids: Vec<_> = (0..compact.graph().node_count())
        .map(|node| compact.node(node).unwrap().external_id)
        .collect();
    ids.sort_unstable();
    assert!(ids.into_iter().eq(rows.keys().copied()));

    let mut recalled = [0; 2];
    for _ in 0..QUERIES {
        let query = vector();
        let mut exact: Vec<_> = rows
            .iter()
            .map(|(&id, v)| (id, cosine_distance(v, &query).unwrap()))
            .collect();
        exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        for (total, hits) in recalled
            .iter_mut()
            .zip([compact.search(&query, 10)?, fresh.search(&query, 10)?])
        {
            assert_eq!(hits.len(), 10);
            let mut last = None;
            for hit in hits {
                let rank = exact
                    .iter()
                    .position(|&pair| pair == (hit.id, hit.distance))
                    .unwrap();
                assert!(last.is_none_or(|prior| prior < rank));
                last = Some(rank);
                *total += usize::from(rank < 10);
            }
        }
    }
    let [rebuilt, fresh] = recalled.map(|count| count as f64 / (10 * QUERIES) as f64);
    eprintln!("recall@10 compact={rebuilt:.4} fresh={fresh:.4}");
    assert!(rebuilt >= 0.85 && rebuilt + 0.05 >= fresh);
    Ok(())
}
