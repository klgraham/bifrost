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
    Config, ExternalId, HnswIndex, HnswSnapshot, Result, SearchHit, vector::cosine_distance,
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
    fn try_append(&mut self, write: Write) -> std::result::Result<(), Write> {
        if self.pending.len() == LIMIT {
            return Err(write);
        }
        self.pending.push(write);
        Ok(())
    }

    fn search(&self, query: &Vector, k: usize) -> Result<Vec<SearchHit>> {
        // A later change to the same ID wins, even across a worker's cutoff.
        let latest: BTreeMap<_, _> = self.pending.iter().copied().collect();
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
    index.insert(40, &west)?;
    let mut view = View {
        base: Arc::new(index.snapshot()),
        pending: Vec::new(),
    };
    drop(index);

    view.try_append((20, Some(north))).unwrap();
    view.try_append((10, Some(east))).unwrap();
    let worker = view.fold();
    view.try_append((20, Some(west))).unwrap();
    view.try_append((30, None)).unwrap();
    let hits = view.search(&east, 3)?;
    assert_eq!(
        hits.iter().map(|h| (h.id, h.distance)).collect::<Vec<_>>(),
        [(10, 0.), (20, 2.), (40, 2.)]
    );

    // At the limit apply backpressure. Wait for the worker, then retry
    // the unaccepted write. A service could instead tell its client to retry.
    let deferred = view.try_append((50, Some(north))).unwrap_err();
    assert!(view.publish(worker)?);
    assert_eq!(view.pending.len(), 2);
    assert_eq!(view.search(&east, 3)?, hits);
    view.try_append(deferred).unwrap();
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
    view.try_append((10, None)).unwrap();
    assert!(view.publish(retry)?);
    assert_eq!(view.base.retired_len(), 0);
    assert_eq!(view.search(&east, 1)?[0].id, 50);
    Ok(())
}

#[test]
fn buffered_search_and_publication() -> Result<()> {
    main()
}
