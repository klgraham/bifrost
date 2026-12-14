use bifrost::{Config, Error, HnswIndex, Result, SearchHit};

const EAST: [f32; 2] = [1.0, 0.0];
const NORTH: [f32; 2] = [0.0, 1.0];
const WEST: [f32; 2] = [-1.0, 0.0];

fn config() -> Config {
    Config {
        dim: 2,
        level_mult: 0.5,
        rng_seed: Some(0x5EED_5EED),
        ..Config::default()
    }
}

fn ids(hits: &[SearchHit]) -> Vec<u64> {
    hits.iter().map(|hit| hit.id).collect()
}

#[test]
fn disconnected_ties_fill_to_k_after_removal_or_query_mask() -> Result<()> {
    let mut index = HnswIndex::new(config())?;
    for id in 1..=512 {
        index.insert(id, &EAST)?;
    }
    let before = index.snapshot();
    assert_eq!(
        ids(&before.search(&EAST, 512)?),
        (1..=33).collect::<Vec<_>>()
    );
    let mut batch = before.begin_batch();
    for id in 1..=33 {
        assert!(batch.remove(id)?);
    }
    let after = batch.finish()?;
    assert_eq!(after.len(), 479);
    assert_eq!(after.graph().node_count(), 512);
    for k in [1, 4] {
        let expected = &[34, 35, 36, 37][..k];
        let masked = before.search_filtered_with_stats(&EAST, k, |id| id > 33)?;
        assert!(masked.used_fallback);
        assert_eq!(ids(&masked.hits), expected);
        assert_eq!(after.search(&EAST, k)?, masked.hits);
        assert_eq!(after.search_with_ef(&EAST, k, 1)?, masked.hits);
        assert!(
            after
                .search_filtered_with_stats(&EAST, k, |_| true)?
                .used_fallback
        );
    }
    assert_eq!(ids(&before.search(&EAST, 1)?), [1]);
    assert_eq!(before.len(), 512);
    Ok(())
}

#[test]
fn hidden_entry_and_bridge_route_without_a_scan() -> Result<()> {
    // The bridge is farther from the query than the entry. Letting even one
    // hidden node tighten the ef=1 bound would stop before the only match.
    let mut index = HnswIndex::new(Config {
        m: 1,
        ef_search: 1,
        level_mult: 1.0,
        ..config()
    })?;
    index.insert(90, &EAST)?;
    index.insert(80, &NORTH)?;
    index.insert(70, &WEST)?;
    let before = index.snapshot();
    assert_eq!(before.entry_point(), Some(0));
    assert_eq!(before.edges(0, 0), [1]);
    assert_eq!(before.edges(0, 1), [0, 2]);

    let mut batch = before.begin_batch();
    assert!(batch.remove(90)?);
    let after = batch.finish()?;
    for snapshot in [&before, &after] {
        let result = snapshot.search_filtered_with_stats(&EAST, 1, |id| id == 70)?;
        assert!(!result.used_fallback);
        assert_eq!(
            result.hits,
            [SearchHit {
                id: 70,
                distance: 2.0
            }]
        );
    }
    assert_eq!(ids(&after.search(&EAST, 1)?), [80]);
    Ok(())
}

#[test]
fn writes_follow_batch_order_and_only_the_last_version_is_live() -> Result<()> {
    let mut index = HnswIndex::new(config())?;
    index.insert(7, &EAST)?;
    let before = index.snapshot();
    let mut batch = before.begin_batch();
    assert!(!batch.remove(8)?);
    batch.upsert(8, &EAST)?;
    assert!(batch.remove(8)?);
    assert!(!batch.remove(8)?);
    batch.insert(8, &NORTH)?;
    batch.upsert(7, &NORTH)?;
    batch.upsert(7, &WEST)?;
    let after = batch.finish()?;
    assert_eq!(after.len(), 2);
    assert_eq!(after.graph().node_count(), 5);
    let expected = [
        SearchHit {
            id: 8,
            distance: 1.0,
        },
        SearchHit {
            id: 7,
            distance: 2.0,
        },
    ];
    assert_eq!(after.search(&EAST, usize::MAX)?, expected);
    assert_eq!(after.search_filtered(&EAST, 2, |_| true)?, expected);
    assert_eq!(
        after.search_filtered(&EAST, 2, |id| id == 7)?,
        expected[1..]
    );
    assert_eq!(
        before.search(&EAST, 2)?,
        [SearchHit {
            id: 7,
            distance: 0.0
        }]
    );

    let mut duplicate = after.begin_batch();
    duplicate.upsert(7, &EAST)?;
    assert!(matches!(
        duplicate.insert(7, &WEST),
        Err(Error::DuplicateExternalId(7))
    ));
    assert!(matches!(
        duplicate.finish(),
        Err(Error::DuplicateExternalId(7))
    ));
    let mut clear = after.begin_batch();
    assert!(clear.remove(7)?);
    assert!(clear.remove(8)?);
    let empty = clear.finish()?;
    assert!(empty.is_empty());
    assert_eq!(empty.entry_point(), after.entry_point());
    assert!(empty.search(&EAST, 1)?.is_empty());
    let mut retry = empty.begin_batch();
    retry.insert(7, &NORTH)?;
    assert_eq!(retry.finish()?.search(&EAST, 1)?[0].distance, 1.0);
    assert_eq!(after.search(&EAST, 2)?, expected);
    Ok(())
}

#[test]
fn failed_replacement_aborts_the_entire_batch() -> Result<()> {
    let mut index = HnswIndex::new(config())?;
    index.insert(7, &EAST)?;
    index.insert(8, &NORTH)?;
    let before = index.snapshot();
    let original = before.search(&EAST, 2)?;
    for invalid in [&[0.0][..], &[0.0, 0.0], &[f32::NAN, 0.0]] {
        let mut batch = before.begin_batch();
        assert!(batch.remove(8)?);
        batch.upsert(7, &WEST)?;
        let errors = [
            batch.upsert(7, invalid).unwrap_err(),
            batch.remove(7).unwrap_err(),
            batch.upsert(7, &NORTH).unwrap_err(),
            batch.insert(8, &EAST).unwrap_err(),
            batch.finish().unwrap_err(),
        ];
        for error in errors {
            if invalid.len() == 1 {
                assert!(matches!(
                    error,
                    Error::DimensionMismatch {
                        expected: 2,
                        actual: 1
                    }
                ));
            } else {
                assert!(matches!(error, Error::InvalidVector(_)));
            }
        }
    }
    assert_eq!(before.search(&EAST, 2)?, original);
    assert_eq!(before.graph().node_count(), 2);
    Ok(())
}

#[test]
fn masks_are_query_local_and_preserve_validation_and_hit_order() -> Result<()> {
    let mut index = HnswIndex::new(Config {
        check_vectors: true,
        ..config()
    })?;
    for (id, vector) in [(70, NORTH), (80, EAST), (5, NORTH), (10, WEST)] {
        index.insert(id, &vector)?;
    }
    let snapshot = index.snapshot();
    assert!(snapshot.search_filtered(&EAST, 0, |_| panic!())?.is_empty());
    assert!(snapshot.search_filtered(&EAST, 3, |_| false)?.is_empty());
    assert_eq!(
        ids(&snapshot.search_filtered(&EAST, 4, |id| id != 80)?),
        [5, 70, 10]
    );
    let all = snapshot.search_filtered(&EAST, 4, |_| true)?;
    assert_eq!(ids(&all), [80, 5, 70, 10]);
    assert_eq!(all, snapshot.search(&EAST, 4)?);
    assert!(matches!(
        snapshot.search_filtered(&[0.0], 0, |_| true),
        Err(Error::DimensionMismatch { .. })
    ));
    assert!(matches!(
        snapshot.search_filtered(&[0.0; 2], 1, |_| true),
        Err(Error::InvalidVector(_))
    ));
    Ok(())
}
