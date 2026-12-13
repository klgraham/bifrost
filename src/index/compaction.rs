use std::{ops::Bound, sync::Arc};

use super::{HnswIndex, HnswSnapshot, Result, VisitedList};

/// A private rebuild of one immutable snapshot. Move it to a worker or
/// advance it inline. Drop it to cancel or to release its source and scratch.
///
/// Only [`Self::step`] can return the rebuilt snapshot, once every live ID
/// has been inserted. Publishing that candidate is the caller's responsibility.
#[derive(Debug)]
#[must_use]
pub struct HnswCompaction {
    source: HnswSnapshot,
    output: HnswIndex,
}

impl HnswSnapshot {
    /// Number of removed or superseded physical nodes, in constant time.
    /// Each one still occupies space and can route searches in this snapshot.
    #[must_use]
    pub fn retired_len(&self) -> usize {
        self.graph.node_count() as usize - self.len()
    }

    /// Starts compaction in O(1). No thread is started and no writes are blocked.
    ///
    /// The rebuild shares immutable coordinates and reconstructs adjacency in
    /// external ID order using the captured configuration and random stream.
    /// Node numbers, levels, entry point and approximate neighbors can change.
    /// If no nodes are retired, the original graph is reused.
    ///
    /// Check that the source is still current under the same lock used to
    /// publish. A stale candidate would overwrite newer changes.
    ///
    /// ```
    /// # use bifrost::{Config, HnswIndex};
    /// use std::sync::{Arc, Mutex};
    /// # let mut index = HnswIndex::new(Config { dim: 2, ..Config::default() })?;
    /// # index.insert(1, &[1.0, 0.0])?;
    /// # index.insert(2, &[0.0, 1.0])?;
    /// # let mut changes = index.snapshot().begin_batch();
    /// # changes.remove(1)?;
    /// # let snapshot = changes.finish()?;
    /// let published = Mutex::new(Arc::new(snapshot));
    /// let base = Arc::clone(&published.lock().unwrap());
    /// let mut work = base.begin_compaction();
    /// let candidate = loop {
    ///     if let Some(done) = work.step(64)? {
    ///         break Arc::new(done);
    ///     }
    /// };
    /// drop(work);
    /// let mut current = published.lock().unwrap();
    /// if Arc::ptr_eq(&base, &current) {
    ///     *current = candidate;
    /// } // Otherwise discard the candidate and retry from the newer base.
    /// # assert_eq!(current.retired_len(), 0);
    /// # Ok::<(), bifrost::Error>(())
    /// ```
    pub fn begin_compaction(&self) -> HnswCompaction {
        let output = if self.retired_len() == 0 {
            HnswIndex::from_snapshot(self.clone(), VisitedList::new())
        } else {
            HnswIndex::empty(self.config, self.rng.clone())
        };
        HnswCompaction {
            source: self.clone(),
            output,
        }
    }
}

impl HnswCompaction {
    /// Number of live vectors still to insert. Zero for a complete or
    /// already compact graph, including an empty live set.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.source.len() - self.output.len()
    }

    /// Inserts at most `max_vectors` live vectors and returns `None` while
    /// work remains. This bounds insertions, not elapsed time or edge visits.
    /// A zero budget only polls. Once complete, every call returns an O(1)
    /// clone of the same result. Drop the job to release the source.
    ///
    /// On error the failing insert rolls back. Retrying resumes at that ID.
    /// Neither the source nor a published snapshot is modified.
    pub fn step(&mut self, max_vectors: usize) -> Result<Option<HnswSnapshot>> {
        if self.remaining() == 0 {
            return Ok(Some(self.output.snapshot()));
        }
        if max_vectors == 0 {
            return Ok(None);
        }
        // The largest successfully inserted ID is the cursor. An exclusive
        // bound handles sparse IDs (including u32::MAX) without arithmetic,
        // a scan over retired nodes, or a second list of IDs.
        let start = self
            .output
            .state
            .external_to_internal
            .last()
            .map_or(Bound::Unbounded, |(&id, _)| Bound::Excluded(id));
        let live = self
            .source
            .external_to_internal
            .range((start, Bound::Unbounded));
        for (&id, &node) in live.take(max_vectors) {
            let vector = self.source.graph.shared_vector(node);
            self.output.insert_atomic(id, Arc::clone(vector))?;
        }
        Ok((self.remaining() == 0).then(|| self.output.snapshot()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Error};
    use std::collections::BTreeMap;

    #[test]
    fn failed_reverse_link_retries_the_same_live_id_and_level() -> Result<()> {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            rng_seed: Some(61),
            level_mult: 0.5,
            ..Config::default()
        })?;
        index.insert(9, &[1., 0.])?;
        index.insert(0, &[0., 1.])?;
        index.insert(u32::MAX, &[-1., 0.])?;
        let mut batch = index.snapshot().begin_batch();
        batch.upsert(9, &[0., -1.])?;
        let source = batch.finish()?;
        let hits = source.search(&[1., 0.], 3)?;
        let mut job = source.begin_compaction();
        job.output.state.graph.fail_next_add_edge_from(0);
        assert!(matches!(job.step(3), Err(Error::InvalidNode(0))));
        assert_eq!(job.remaining(), 2);
        assert!(job.step(0)?.is_none());
        assert_eq!(source.search(&[1., 0.], 3)?, hits);

        let retry = job.step(2)?.unwrap();
        let clean = source.begin_compaction().step(3)?.unwrap();
        assert_eq!(retry.entry_point(), clean.entry_point());
        assert_eq!(retry.rng.0.get_word_pos(), clean.rng.0.get_word_pos());
        for node in 0..3 {
            assert_eq!(retry.node(node), clean.node(node));
            for level in 0..clean.layer_count() {
                assert_eq!(retry.edges(level, node), clean.edges(level, node));
            }
        }
        Ok(())
    }

    #[test]
    fn shares_only_current_coordinates_and_releases_retired_storage() -> Result<()> {
        let mut batch = HnswIndex::new(Config {
            dim: 2,
            rng_seed: Some(4),
            ..Config::default()
        })?
        .snapshot()
        .begin_batch();
        let mut rows = BTreeMap::new();
        for id in 0..100 {
            let vector = [1., -0.];
            rows.insert(id, vector);
            batch.insert(id, &vector)?;
        }
        for id in 0..100 {
            if id % 3 == 0 {
                rows.remove(&id);
                batch.remove(id)?;
            } else if id % 2 == 0 {
                let vector = [-0.6, 0.8];
                rows.insert(id, vector);
                batch.upsert(id, &vector)?;
            }
        }
        let source = batch.finish()?;
        let removed = Arc::downgrade(source.graph.shared_vector(0));
        let replaced = Arc::downgrade(source.graph.shared_vector(2));
        let edges = Arc::downgrade(source.graph.edge_list(0, 1).unwrap());
        let compact = source.begin_compaction().step(usize::MAX)?.unwrap();
        assert_eq!(compact.len(), rows.len());
        for id in rows.keys() {
            let old = *source.external_to_internal.get(id).unwrap();
            let new = *compact.external_to_internal.get(id).unwrap();
            assert!(Arc::ptr_eq(
                compact.graph.shared_vector(new),
                source.graph.shared_vector(old)
            ));
        }
        assert!(removed.upgrade().is_some());
        drop(source);
        assert!(removed.upgrade().is_none());
        assert!(replaced.upgrade().is_none());
        assert!(edges.upgrade().is_none());
        // Tied clusters can be unreachable through approximate search.
        // Inspect every live coordinate directly after releasing the source.
        for (id, vector) in rows {
            let node = *compact.external_to_internal.get(&id).unwrap();
            let coordinates = compact.graph.vector(node);
            assert!(
                coordinates
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .eq(vector.map(f32::to_bits))
            );
        }
        Ok(())
    }
}
