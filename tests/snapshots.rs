use std::{sync::Barrier, thread};

use bifrost::{Config, Error, HnswIndex, HnswSnapshot, NodeMeta};

fn vector(id: u64) -> [f32; 2] {
    let angle = id as f32 * 0.67;
    [angle.cos(), angle.sin()]
}

fn writer(count: u64) -> HnswIndex {
    let mut index = HnswIndex::new(Config {
        dim: 2,
        m: 4,
        level_mult: 0.5,
        max_level: 6,
        rng_seed: Some(0x5EED_5EED),
        ..Config::default()
    })
    .unwrap();
    for id in 0..count {
        index.insert(id, &vector(id)).unwrap();
    }
    index
}

// Copy the observations so a mutation through a shared handle cannot make
// both sides of the assertion change together.
#[derive(Debug, PartialEq)]
struct Topology {
    entry: Option<u32>,
    level: u8,
    nodes: Vec<(NodeMeta, Vec<Vec<u32>>)>,
}

fn topology(snapshot: &HnswSnapshot) -> Topology {
    Topology {
        entry: snapshot.entry_point(),
        level: snapshot.entry_level(),
        nodes: (0..snapshot.graph().node_count())
            .map(|id| {
                let edges = (0..snapshot.layer_count())
                    .map(|level| snapshot.edges(level, id).to_vec())
                    .collect();
                (snapshot.node(id).unwrap(), edges)
            })
            .collect(),
    }
}

#[test]
fn graph_diagnostics_omit_embedding_coordinates() {
    let mut index = writer(0);
    let coordinate = -std::f32::consts::FRAC_1_SQRT_2;
    index.insert(17, &[coordinate; 2]).unwrap();
    let snapshot = index.snapshot();
    let batch = snapshot.begin_batch();
    for value in [
        index.graph() as &dyn std::fmt::Debug,
        &index,
        &snapshot,
        &batch,
    ] {
        for diagnostic in [format!("{value:?}"), format!("{value:#?}")] {
            assert!(!diagnostic.contains(&coordinate.to_string()));
        }
    }
}

#[test]
fn old_readers_keep_their_topology_and_hits_across_branches() {
    fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<HnswSnapshot>();

    let mut index = writer(0);
    index.set_level_mult(1.0).unwrap();
    index.insert(50, &vector(0)).unwrap();
    index.insert(75, &vector(1)).unwrap();
    index.set_level_mult(0.0).unwrap(); // The next node must become the new entry.
    let before = index.snapshot();
    let original = topology(&before);
    let query = vector(2);
    let hits = before.search(&query, 10).unwrap();

    index.set_ef_search(1).unwrap();
    index.set_level_mult(1.0).unwrap();
    index.insert(999, &query).unwrap();
    drop(index);
    assert_eq!(before.config().ef_search, 100);
    assert_eq!(topology(&before), original);

    let start = Barrier::new(3);
    let after = thread::scope(|scope| {
        let mut batch = before.begin_batch();
        batch.insert(1001, &query).unwrap();
        let mut readers = Vec::new();
        for _ in 0..2 {
            let reader = before.clone();
            let (barrier, expected) = (&start, &hits);
            readers.push(scope.spawn(move || {
                barrier.wait();
                for _ in 0..128 {
                    assert_eq!(&reader.search(&query, 10).unwrap(), expected);
                }
                topology(&reader)
            }));
        }
        start.wait();
        for id in 1002..=1128 {
            batch.insert(id, &vector(id)).unwrap();
        }
        let after = batch.finish().unwrap();
        for reader in readers {
            assert_eq!(reader.join().unwrap(), original);
        }
        after
    });

    assert_eq!(after.len(), 130);
    assert_eq!(after.entry_point(), Some(2));
    assert_eq!(after.entry_level(), 6);
    assert!((0..2).any(|node| before.edges(0, node) != after.edges(0, node)));
    for node in 2..130 {
        assert_eq!(after.node(node).unwrap().external_id, u64::from(node) + 999);
    }
    assert_eq!(after.search(&query, 1).unwrap()[0].id, 1001);
    assert_eq!(topology(&before), original);
    assert_eq!(before.search_with_ef(&query, 10, 1).unwrap(), hits);
}

#[test]
fn aborted_batches_cannot_publish_a_prefix_and_retries_match_fresh_construction() {
    let base = writer(37).snapshot();
    let original = topology(&base);
    for (id, bad) in [
        (7, vector(7)),
        (37, vector(37)),
        (38, [f32::NAN, 0.0]),
        (38, [0.0, 0.0]),
    ] {
        let mut batch = base.begin_batch();
        batch.insert(37, &vector(37)).unwrap();
        let first = batch.insert(id, &bad).unwrap_err();
        let later = batch.insert(39, &vector(39)).unwrap_err();
        let final_error = batch.finish().unwrap_err();
        for error in [first, later, final_error] {
            match id {
                38 => assert!(matches!(error, Error::InvalidVector(_))),
                _ => assert!(matches!(error, Error::DuplicateExternalId(found) if found == id)),
            }
        }
    }

    let mut wrong_dim = base.begin_batch();
    wrong_dim.insert(37, &vector(37)).unwrap();
    assert!(matches!(
        wrong_dim.insert(38, &[1.0]),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        wrong_dim.finish(),
        Err(Error::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));

    let mut abandoned = base.begin_batch();
    abandoned.insert(37, &vector(37)).unwrap();
    drop(abandoned);

    // An application can also drop a finished candidate if its commit fails.
    let extend = |from: &HnswSnapshot, end| {
        let mut batch = from.begin_batch();
        for id in from.len() as u64..end {
            batch.insert(id, &vector(id)).unwrap();
        }
        batch.finish().unwrap()
    };
    drop(extend(&base, 65));
    assert_eq!(topology(&base), original);
    let first = extend(&base, 65);
    let retry = extend(&first, 129);
    let fresh = writer(129).snapshot();
    assert_eq!(topology(&retry), topology(&fresh));
    for id in 0..129 {
        assert_eq!(
            retry.search(&vector(id), 10).unwrap(),
            fresh.search(&vector(id), 10).unwrap()
        );
    }
    assert_eq!(topology(&base), original);
}

#[test]
fn low_bit_collisions_stay_independent_across_batches_and_compaction() -> bifrost::Result<()> {
    let high = (1_u64 << 32) + 7;
    let east = [1., 0.];
    let west = [-1., 0.];
    let mut index = writer(0);
    index.insert(7, &east)?;
    index.insert(high, &west)?;
    let before = index.snapshot();
    let original = topology(&before);
    assert!(matches!(index.insert(high, &east), Err(Error::DuplicateExternalId(id)) if id == high));
    assert_eq!(topology(&index.snapshot()), original);

    let mut batch = before.begin_batch();
    batch.upsert(high, &east)?;
    assert!(batch.remove(7)?);
    batch.insert(7, &west)?;
    let after = batch.finish()?;
    let mut job = after.begin_compaction();
    assert!(job.step(1)?.is_none());
    let compact = job.step(1)?.unwrap();
    for view in [&after, &compact] {
        assert_eq!(view.search(&east, 1)?[0].id, high);
        assert_eq!(
            view.search_filtered(&east, 1, |id| id == 7)?[0].distance,
            2.
        );
        assert_eq!(view.search_filtered(&east, 2, |id| id == high)?[0].id, high);
    }
    assert_eq!(before.search(&east, 1)?[0].id, 7);
    assert_eq!(before.search(&west, 1)?[0].id, high);
    Ok(())
}

#[test]
fn empty_batch_and_first_insert_are_independent() {
    let base = writer(0).snapshot();
    let empty = base.begin_batch().finish().unwrap();
    assert!(empty.is_empty());
    assert!(empty.search(&vector(0), 10).unwrap().is_empty());
    let mut batch = empty.begin_batch();
    batch.insert(u64::MAX, &vector(0)).unwrap();
    let after = batch.finish().unwrap();
    assert_eq!(after.search(&vector(0), 1).unwrap()[0].id, u64::MAX);
    assert!(empty.is_empty());
    assert!(base.is_empty());
}
