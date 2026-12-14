use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use bifrost::{Config, Error, HnswIndex, LoadedHnsw, SearchHit, SearchScratch};

fn temporary_file(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bifrost-search-{label}-{}-{}.hnsw",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    ))
}

fn four_node_index(ef_search: u16) -> HnswIndex {
    let mut index = HnswIndex::new(Config {
        dim: 2,
        ef_search,
        rng_seed: Some(1),
        ..Config::default()
    })
    .unwrap();
    for (id, vector) in [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        .iter()
        .enumerate()
    {
        index.insert(id as u64, vector).unwrap();
    }
    index
}

#[test]
fn full_width_ids_survive_ties_and_a_mapped_format_upgrade() -> bifrost::Result<()> {
    let path = temporary_file("wide-ids");
    let mut index = HnswIndex::new(Config {
        dim: 2,
        level_mult: 1.0,
        rng_seed: Some(62),
        ..Config::default()
    })?;
    let query = [1., 0.];
    let max32 = u64::from(u32::MAX);
    let high = 1_u64 << 32;
    let ids = [0, max32, high, high + 7, 7, u64::MAX];
    for &id in &ids[..2] {
        index.insert(id, &query)?;
    }
    index.save(&path)?;
    let compact = LoadedHnsw::open(&path)?;
    assert_eq!(compact.header().version, 3);

    for &id in &ids[2..] {
        index.insert(id, &query)?;
    }
    let pinned = index.snapshot();
    let k = ids.len();
    let expected = [0, 7, max32, high, high + 7, u64::MAX].map(|id| SearchHit { id, distance: 0. });
    assert_eq!(index.search(&query, k)?, expected);
    assert_eq!(index.search_with_ef(&query, k, 1)?, expected);
    assert_eq!(pinned.search(&query, k)?, expected);
    assert_eq!(pinned.search_with_ef(&query, k, 1)?, expected);

    index.save(&path)?;
    let wide = LoadedHnsw::open(&path)?;
    assert_eq!(wide.header().version, 4);
    assert_eq!(wide.search(&query, k)?, expected);
    assert_eq!(wide.search_with_ef(&query, k, 1)?, expected);
    for (node, id) in (0..).zip(ids) {
        let meta = index.node(node).unwrap();
        assert_eq!(meta.external_id, id);
        assert_eq!(meta.vector_offset, 2 * node);
        assert_eq!(pinned.node(node), Some(meta));
        assert_eq!(wide.node(node), Some(meta));
        assert_eq!(
            wide.edges(0, node).iter().collect::<Vec<_>>(),
            index.edges(0, node)
        );
    }
    // The original mapping still refers to the compact file after rename.
    assert_eq!(compact.node(1).unwrap().external_id, max32);
    assert_eq!(compact.search(&query, k)?, [expected[0], expected[2]]);
    drop((compact, wide));
    fs::remove_file(path)?;
    Ok(())
}

#[test]
fn search_returns_k_when_larger_than_ef_search() {
    let index = four_node_index(2);
    let query = [1.0_f32, 0.0];
    let live = index.search(&query, 4).unwrap();
    assert_eq!(live.len(), 4);
    assert_eq!(index.search_with_ef(&query, 4, 2).unwrap(), live);
    assert_eq!(index.config().ef_search, 2);

    let path = temporary_file("k-gt-ef");
    index.save(&path).unwrap();
    let loaded = LoadedHnsw::open(&path).unwrap();
    assert_eq!(loaded.search(&query, 4).unwrap(), live);
    assert_eq!(loaded.search_with_ef(&query, 4, 2).unwrap(), live);
    drop(loaded);
    fs::remove_file(path).unwrap();
}

#[test]
fn loaded_search_rejects_non_finite_and_unnormalized_when_checked() {
    let index = four_node_index(4);
    let path = temporary_file("check-vectors");
    index.save(&path).unwrap();
    let mut loaded = LoadedHnsw::open(&path).unwrap();
    assert!(!loaded.header().config().check_vectors);
    loaded.set_check_vectors(true);
    assert!(matches!(
        loaded.search(&[f32::NAN, 0.0], 1),
        Err(Error::InvalidVector(_))
    ));
    assert!(matches!(
        loaded.search(&[f32::INFINITY, 0.0], 1),
        Err(Error::InvalidVector(_))
    ));
    assert!(matches!(
        loaded.search(&[2.0, 0.0], 1),
        Err(Error::InvalidVector(_))
    ));
    assert_eq!(loaded.search(&[1.0, 0.0], 1).unwrap()[0].id, 0);
    drop(loaded);
    fs::remove_file(path).unwrap();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "unit-normalized")]
fn loaded_search_debug_asserts_unnormalized_query() {
    let index = four_node_index(4);
    let path = temporary_file("check-vectors-debug");
    index.save(&path).unwrap();
    let loaded = LoadedHnsw::open(&path).unwrap();
    let _ = loaded.search(&[2.0, 0.0], 1);
}

#[test]
fn reusable_queries_replace_hits_across_readers_and_errors() -> bifrost::Result<()> {
    let mut scratch = SearchScratch::default();
    let mut hits = Vec::with_capacity(16);
    let allocation = hits.as_ptr();
    for (dim, count) in [(8, 10), (2, 3), (4, 0), (12, 12)] {
        let mut index = HnswIndex::new(Config {
            dim,
            ef_search: 2,
            rng_seed: Some(63),
            ..Config::default()
        })?;
        index.set_check_vectors(true);
        let mut query = vec![0.; dim as usize];
        query[0] = 1.;
        for id in (0..count).rev() {
            index.insert(id, &query)?;
        }
        let path = temporary_file("reuse");
        index.save(&path)?;
        let mut mapped = LoadedHnsw::open(&path)?;
        mapped.set_check_vectors(true);
        let snapshot = index.snapshot();
        macro_rules! check {
            ($reader:ident) => {{
                for (k, ef) in [(16, 1), (1, 8), (0, 0), (4, 2), (3, 0)] {
                    $reader.search_with_ef_into(&query, k, ef, &mut scratch, &mut hits)?;
                    assert_eq!(hits, index.search_with_ef(&query, k, ef)?);
                }
                for bad in [&query[..1], &vec![0.; query.len()][..]] {
                    let expected = $reader.search(bad, 0).unwrap_err();
                    let err = $reader
                        .search_into(bad, 0, &mut scratch, &mut hits)
                        .unwrap_err();
                    assert_eq!(format!("{err:?}"), format!("{expected:?}"));
                    assert!(hits.is_empty());
                    $reader.search_into(&query, 16, &mut scratch, &mut hits)?;
                    assert_eq!(
                        hits,
                        (0..count)
                            .map(|id| SearchHit { id, distance: 0. })
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(hits.as_ptr(), allocation);
                }
            }};
        }
        check!(index);
        check!(mapped);
        check!(snapshot);
        drop(mapped);
        fs::remove_file(path)?;
    }
    Ok(())
}

#[test]
fn independent_workers_share_readers() -> bifrost::Result<()> {
    let index = four_node_index(4);
    let path = temporary_file("workers");
    index.save(&path)?;
    let mapped = LoadedHnsw::open(&path)?;
    let mut batch = index.snapshot().begin_batch();
    batch.remove(3)?;
    let snapshot = batch.finish()?;
    let barrier = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        for (id, query) in [(0, [1., 0.]), (1, [0., 1.]), (2, [-1., 0.])] {
            let (index, mapped, snapshot, barrier) = (&index, &mapped, &snapshot, &barrier);
            scope.spawn(move || {
                let mut scratch = SearchScratch::default();
                let mut hits = Vec::new();
                barrier.wait();
                for _ in 0..64 {
                    index
                        .search_into(&query, 4, &mut scratch, &mut hits)
                        .unwrap();
                    assert_eq!(hits[0], SearchHit { id, distance: 0. });
                    mapped
                        .search_into(&query, 1, &mut scratch, &mut hits)
                        .unwrap();
                    assert_eq!(hits, [SearchHit { id, distance: 0. }]);
                    snapshot
                        .search_into(&query, 4, &mut scratch, &mut hits)
                        .unwrap();
                    assert_eq!(hits.len(), 3);
                    assert_eq!(hits[0].id, id);
                    assert!(hits.iter().all(|hit| hit.id != 3));
                }
            });
        }
    });
    drop(mapped);
    fs::remove_file(path)?;
    Ok(())
}
