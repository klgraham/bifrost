//! Run with `cargo run --example buffered_writes`.
//! One foreground owner serializes appends and publication. Workers only see
//! captured inputs. The buffer holds at most LIMIT validated writes, including
//! any prefix still being folded into the graph.
use std::{
    collections::BTreeMap,
    sync::Arc,
    thread::{self, JoinHandle},
};

use bifrost::{
    Config, ExternalId, HnswIndex, HnswSnapshot, Result, SearchHit,
    vector::{check_normalized_vector, cosine_distance},
};

const LIMIT: usize = 4;
type Vector = [f32; 2];
type Write = (ExternalId, Option<Vector>); // None removes this ID.

struct View {
    base: Arc<HnswSnapshot>,
    pending: Vec<Write>,
}

struct Worker {
    base: Arc<HnswSnapshot>,
    captured: usize,
    task: JoinHandle<Result<HnswSnapshot>>,
}

impl View {
    // Return false when full so the caller can retry the write. Reject bad
    // vectors before they affect search results or prevent a later fold.
    fn try_append(&mut self, write: Write) -> Result<bool> {
        if let Some(vector) = &write.1 {
            check_normalized_vector(vector)?;
        }
        if self.pending.len() == LIMIT {
            return Ok(false);
        }
        self.pending.push(write);
        Ok(true)
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchHit>> {
        // A later change to the same ID wins, even across a worker's cutoff.
        let mut latest = BTreeMap::new();
        for &(id, vector) in &self.pending {
            latest.insert(id, vector);
        }
        let mut hits = self
            .base
            .search_filtered(query, k, |id| !latest.contains_key(&id))?;
        for (id, vector) in latest {
            if let Some(v) = vector {
                hits.push(SearchHit {
                    id,
                    distance: cosine_distance(&v, query)?,
                });
            }
        }
        hits.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        hits.truncate(k);
        Ok(hits)
    }

    fn fold(&self) -> Worker {
        let writes = self.pending.clone();
        let mut batch = self.base.begin_batch();
        Worker {
            base: self.base.clone(),
            captured: writes.len(),
            task: thread::spawn(move || {
                for (id, vector) in writes {
                    if let Some(v) = vector {
                        batch.upsert(id, &v)?;
                    } else {
                        batch.remove(id)?;
                    }
                }
                batch.finish()
            }),
        }
    }

    // Reclaim the physical graph independently of ordinary batch writes.
    fn compact(&self) -> Worker {
        let mut job = self.base.begin_compaction();
        Worker {
            base: self.base.clone(),
            captured: 0,
            task: thread::spawn(move || {
                loop {
                    if let Some(snapshot) = job.step(64)? {
                        return Ok(snapshot);
                    }
                    thread::yield_now();
                }
            }),
        }
    }

    fn publish(&mut self, worker: Worker) -> Result<bool> {
        let next = worker.task.join().expect("worker panicked")?;
        // Every publication installs a new Arc. Until then the buffer can
        // only grow, so the captured prefix is still exactly the same.
        if !Arc::ptr_eq(&worker.base, &self.base) {
            return Ok(false);
        }
        self.base = Arc::new(next);
        self.pending.drain(..worker.captured);
        Ok(true)
    }
}

fn main() -> Result<()> {
    let east = [1., 0.];
    let north = [0., 1.];
    let west = [-1., 0.];
    let mut index = HnswIndex::new(Config {
        dim: 2,
        rng_seed: Some(61),
        ..Config::default()
    })?;
    index.insert(20, &east)?;
    index.insert(30, &north)?;
    let other_id = (1_u64 << 32) + 20; // Shares the low 32 bits with ID 20.
    index.insert(other_id, &west)?;
    let mut view = View {
        base: Arc::new(index.snapshot()),
        pending: Vec::new(),
    };
    drop(index);

    assert!(view.try_append((20, Some(north)))?);
    assert!(view.try_append((10, Some(east)))?);
    let worker = view.fold();
    assert!(view.try_append((20, Some(west)))?);
    assert!(view.try_append((30, None))?);
    let hits = view.search(&east, 3)?;
    assert_eq!(
        hits.iter().map(|h| (h.id, h.distance)).collect::<Vec<_>>(),
        [(10, 0.), (20, 2.), (other_id, 2.)]
    );

    // At the limit apply backpressure. Wait for the worker, then retry
    // the unaccepted write. A service could instead tell its client to retry.
    let write = (50, Some(north));
    if !view.try_append(write)? {
        assert!(view.publish(worker)?);
        assert_eq!(view.pending.len(), 2);
        assert_eq!(view.search(&east, 3)?, hits);
        assert!(view.try_append(write)?);
    }
    assert_eq!(view.pending.len(), 3);
    let expected = view.search(&east, 3)?;
    assert_eq!(
        expected.iter().map(|h| h.id).collect::<Vec<_>>(),
        [10, 50, 20]
    );

    let stale = view.compact();
    let worker = view.fold();
    assert!(view.publish(worker)?);
    assert!(!view.publish(stale)?);
    assert!(view.base.retired_len() > 0);
    let retry = view.compact();
    assert!(view.try_append((10, None))?);
    assert!(view.publish(retry)?);
    assert_eq!(view.base.retired_len(), 0);
    assert_eq!(view.search(&east, 1)?[0].id, 50);
    Ok(())
}

#[test]
fn buffered_search_and_publication() -> Result<()> {
    main()
}

#[test]
fn invalid_vectors_never_enter_the_buffer() -> Result<()> {
    let index = HnswIndex::new(Config {
        dim: 2,
        ..Config::default()
    })?;
    let mut view = View {
        base: Arc::new(index.snapshot()),
        pending: Vec::new(),
    };
    for bad in [[3., 0.], [f32::NAN, 0.]] {
        assert!(matches!(
            view.try_append((7, Some(bad))),
            Err(bifrost::Error::InvalidVector(_))
        ));
    }
    assert!(view.pending.is_empty());
    assert!(view.try_append((7, Some([1., 0.])))?);
    let worker = view.fold();
    assert!(view.publish(worker)?);
    assert_eq!(view.search(&[1., 0.], 1)?[0].id, 7);
    Ok(())
}
