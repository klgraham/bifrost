use std::{fmt, path::Path, sync::Arc};

use chacha20::ChaCha12Rng;
use rand::{RngExt, SeedableRng};
use rpds::RedBlackTreeMapSync;

mod compaction;
pub use compaction::HnswCompaction;

use crate::{
    Config, Error, ExternalId, Graph, NodeIndex, NodeMeta, Result, SearchScratch,
    layer::{
        Candidate, SearchGraph, SearchResult, VisitedList, search_knn, search_layer_excluding,
        select_neighbors_heuristic,
    },
    vector::cosine_distance_unchecked,
};

/// A nearest-neighbor result.
///
/// `distance` is the cosine distance already computed for the search
/// candidate. Hits are sorted nearest-first, then by [`ExternalId`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchHit {
    /// External ID of the hit.
    pub id: ExternalId,
    /// Cosine distance (`1 - dot`) already computed for this candidate.
    pub distance: f32,
}

impl SearchHit {
    fn compare(&self, other: &Self) -> std::cmp::Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Result of [`HnswSnapshot::search_filtered_with_stats`].
#[derive(Debug, PartialEq)]
pub struct FilteredSearch {
    /// Eligible live hits ordered by distance, then external ID.
    pub hits: Vec<SearchHit>,
    /// The graph returned too few hits and an exact scan ran.
    pub used_fallback: bool,
}

/// Mutable HNSW index supporting incremental insertion and nearest-neighbor search.
///
/// Call [`HnswIndex::snapshot`] to hold a searchable version while
/// preparing an independent [`HnswBatch`].
/// Persist a built index with [`HnswIndex::save`] and later reopen it for
/// query-only search with [`crate::load_file`] or [`crate::LoadedHnsw::open`].
/// Construction parameters such as [`Config::m`] and [`Config::dim`] are
/// fixed at [`HnswIndex::new`]; use
/// [`HnswIndex::set_ef_search`] to change the stored query candidate width, or
/// [`HnswIndex::search_with_ef`] to override it for one query. Search uses
/// `max(ef_search, k)` so a request larger than the stored width still returns
/// up to `k` hits. Insert and search `debug_assert` finite, near-unit vectors;
/// [`Config::check_vectors`] / [`HnswIndex::set_check_vectors`] make those
/// failures [`Error::InvalidVector`]. [`HnswIndex::build`] assigns IDs
/// `0..n-1` and is a convenience for an empty index; a second `build` or any
/// colliding ID returns [`Error::DuplicateExternalId`]. The graph
/// is inspectable through read-only accessors and cannot be replaced. Neighbor
/// lists are chosen with the paper / hnswlib diversity heuristic. After
/// reverse-link pruning, adjacency may be directed: a dropped outgoing edge is
/// not removed from the peer.
///
/// # Examples
///
/// Query-time candidate width can be changed after construction:
///
/// ```
/// # use bifrost::{Config, HnswIndex};
/// let mut index = HnswIndex::new(Config {
///     dim: 2,
///     rng_seed: Some(1),
///     ..Config::default()
/// })?;
/// index.insert(0, &[1.0, 0.0])?;
/// index.set_ef_search(8)?;
/// assert_eq!(index.config().ef_search, 8);
/// let _ = index.search(&[1.0, 0.0], 1)?;
/// # Ok::<(), bifrost::Error>(())
/// ```
///
/// Replacing the graph or mutating `dim` through the old public fields does
/// not compile:
///
/// ```compile_fail
/// # use bifrost::{Config, Graph, HnswIndex};
/// let mut index = HnswIndex::new(Config {
///     dim: 2,
///     ..Config::default()
/// })
/// .unwrap();
/// index.graph = Graph::new();
/// ```
///
/// ```compile_fail
/// # use bifrost::{Config, HnswIndex};
/// let mut index = HnswIndex::new(Config {
///     dim: 2,
///     ..Config::default()
/// })
/// .unwrap();
/// index.config.dim = 8;
/// ```
#[derive(Debug)]
pub struct HnswIndex {
    state: HnswSnapshot,
    visited: VisitedList,
    #[cfg(test)]
    fail_insert_after_append: bool,
    #[cfg(test)]
    fail_after_prune: bool,
}

/// An owned, immutable in-memory version of an HNSW index.
///
/// Clones share the graph and ID map in O(1). A snapshot is `Send + Sync` and
/// remains searchable after the writer changes or drops. Each branch starts
/// with the captured configuration, entry point and random-level generator.
#[derive(Clone)]
pub struct HnswSnapshot {
    config: Config,
    graph: Graph,
    external_to_internal: RedBlackTreeMapSync<ExternalId, NodeIndex>,
    entry_point: Option<NodeIndex>,
    entry_level: u8,
    rng: LevelRng,
}

impl fmt::Debug for HnswSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HnswSnapshot")
            .field("config", &self.config)
            .field("graph", &self.graph)
            .field("entry_point", &self.entry_point)
            .field("entry_level", &self.entry_level)
            .finish_non_exhaustive()
    }
}

// The same ChaCha12 stream as rand 0.10's StdRng, with a seekable cursor.
// All branches use stream zero. Seeking avoids replaying earlier draws.
#[derive(Debug)]
struct LevelRng(ChaCha12Rng);

impl Clone for LevelRng {
    fn clone(&self) -> Self {
        let mut rng = ChaCha12Rng::from_seed(self.0.get_seed());
        rng.set_word_pos(self.0.get_word_pos());
        Self(rng)
    }
}

/// Private work in progress from [`HnswSnapshot::begin_batch`].
///
/// Operations see earlier changes in the same batch. Drop to abort. The first
/// error discards all pending changes and is returned by every later operation.
#[derive(Debug)]
pub struct HnswBatch {
    pending: Result<HnswIndex>,
}

#[derive(Clone, Copy, PartialEq)]
enum WriteMode {
    Insert,
    Upsert,
}

/// Builds owned hits from layer-0 search candidates.
///
/// Uses each [`Candidate::distance`] instead of recomputing cosine distance.
/// Results are nearest-first; equal distances sort by external id.
pub(crate) fn hits_from_candidates<G: SearchGraph>(
    graph: &G,
    candidates: &[Candidate],
    hits: &mut Vec<SearchHit>,
) {
    hits.extend(candidates.iter().map(|candidate| {
        let node = graph
            .node(candidate.node_index)
            .expect("search candidates refer to existing nodes");
        SearchHit {
            id: node.external_id,
            distance: candidate.distance,
        }
    }));
    hits.sort_unstable_by(SearchHit::compare);
}

impl HnswIndex {
    /// Creates an empty index from a validated [`Config`].
    ///
    /// Construction caps (`dim`, `m`, `ef_construction`, `max_level`) stay
    /// fixed for the life of the index. [`Config::rng_seed`] pins the level
    /// RNG when set; otherwise the process uses operating-system entropy.
    /// Returns [`Error::InvalidConfig`] when validation fails. The new index
    /// has no entry point ([`HnswIndex::entry_point`] is `None`).
    pub fn new(config: Config) -> Result<Self> {
        let config = config.validate()?;
        let rng = config
            .rng_seed
            .map_or_else(rand::make_rng, ChaCha12Rng::seed_from_u64);
        Ok(Self::empty(config, LevelRng(rng)))
    }

    fn empty(config: Config, rng: LevelRng) -> Self {
        let state = HnswSnapshot {
            config,
            graph: Graph::new(),
            external_to_internal: RedBlackTreeMapSync::new_sync(),
            entry_point: None,
            entry_level: 0,
            rng,
        };
        Self::from_snapshot(state, VisitedList::new())
    }

    fn from_snapshot(state: HnswSnapshot, visited: VisitedList) -> Self {
        Self {
            visited,
            state,
            #[cfg(test)]
            fail_insert_after_append: false,
            #[cfg(test)]
            fail_after_prune: false,
        }
    }

    /// Captures an owned, searchable version in O(1), without copying search scratch.
    #[must_use]
    pub fn snapshot(&self) -> HnswSnapshot {
        self.state.clone()
    }

    /// Construction and search parameters captured at [`HnswIndex::new`].
    ///
    /// The returned value is a copy; mutating it does not change the index.
    /// [`Config::m`] and other construction caps stay fixed so reverse-link
    /// pruning cannot be retargeted mid-build.
    #[must_use]
    pub fn config(&self) -> Config {
        self.state.config
    }

    /// Sets the layer-0 candidate width used by [`HnswIndex::search`].
    ///
    /// `ef_search` must be greater than zero. [`HnswIndex::search_with_ef`]
    /// overrides this value for a single query without mutating the stored
    /// config. Both methods still search with `max(ef, k)`.
    pub fn set_ef_search(&mut self, ef_search: u16) -> Result<()> {
        if ef_search == 0 {
            return Err(Error::InvalidConfig("ef_search must be greater than zero"));
        }
        self.state.config.ef_search = ef_search;
        Ok(())
    }

    /// Enables or disables Result-returning vector checks on insert and search.
    ///
    /// Debug builds assert finiteness and near-unit norm regardless. See
    /// [`Config::check_vectors`].
    pub fn set_check_vectors(&mut self, check_vectors: bool) {
        self.state.config.check_vectors = check_vectors;
    }

    /// Sets the random-level stop probability used by later [`HnswIndex::insert`]
    /// calls. Construction caps such as [`Config::m`] are unchanged.
    pub fn set_level_mult(&mut self, level_mult: f64) -> Result<()> {
        if !level_mult.is_finite() || !(0.0..=1.0).contains(&level_mult) {
            return Err(Error::InvalidConfig(
                "level_mult must be finite and between zero and one",
            ));
        }
        self.state.config.level_mult = level_mult;
        Ok(())
    }

    /// Inserts a normalized vector associated with a caller-facing external ID.
    ///
    /// The slice must match [`Config::dim`]. Debug builds assert that every
    /// coordinate is finite and that `||v||` is within
    /// [`crate::vector::UNIT_NORM_TOLERANCE`] of `1`. When
    /// [`Config::check_vectors`] is set, the same failures return
    /// [`Error::InvalidVector`] instead of being accepted in release builds.
    ///
    /// New nodes keep up to [`Config::new_node_neighbors`] links chosen with
    /// the paper / hnswlib diversity heuristic. Each reverse link is then
    /// pruned with the same selector, so a dropped outgoing edge can remain as
    /// an incoming edge on the peer.
    ///
    /// Insertion is transactional. If greedy descent, linking, or reverse-link
    /// pruning returns an error, the caller can retry the same ID: the node is
    /// not visible to [`HnswIndex::search`], and adjacency matches the
    /// pre-insert graph (including lists that prune had already rewritten).
    ///
    /// The graph may hold [`u32::MAX`] nodes (`0..=u32::MAX - 1`). A further
    /// insert returns [`Error::CapacityExceeded`]. Index [`u32::MAX`] is
    /// unused so [`Graph::node_count`] and the on-disk header stay exact.
    pub fn insert(&mut self, id: ExternalId, vector: &[f32]) -> Result<()> {
        self.state.check_vector(vector)?;
        self.insert_atomic(id, vector)
    }

    fn insert_atomic(&mut self, id: ExternalId, vector: impl Into<Arc<[f32]>>) -> Result<()> {
        let mut rollback = InsertRollback::capture(self);
        if let Err(error) =
            self.insert_validated(id, vector, WriteMode::Insert, Some(&mut rollback))
        {
            rollback.restore(self);
            return Err(error);
        }
        Ok(())
    }

    // A batch discards the entire unpublished branch on error. Only the
    // mutable writer and a retryable compaction need an undo log.
    fn insert_validated(
        &mut self,
        id: ExternalId,
        vector: impl Into<Arc<[f32]>>,
        mode: WriteMode,
        mut rollback: Option<&mut InsertRollback>,
    ) -> Result<()> {
        if mode == WriteMode::Insert && self.state.external_to_internal.contains_key(&id) {
            return Err(Error::DuplicateExternalId(id));
        }

        let node_index = self.state.graph.node_count();
        if Graph::node_len_at_u32_cap(node_index as usize) {
            return Err(Error::CapacityExceeded("node count"));
        }
        let dim = u32::from(self.state.config.dim);
        let vector_end = (node_index + 1)
            .checked_mul(dim)
            .ok_or(Error::CapacityExceeded("vector data"))?;
        let level = random_level(
            &mut self.state.rng.0,
            self.state.config.max_level,
            self.state.config.level_mult,
        );
        // Ordinary inserts allocate the coordinates once. Compaction passes
        // an existing Arc, independent of the old node and its links.
        let vector = vector.into();
        self.state.graph.insert_node(
            node_index,
            id,
            level,
            vector_end - dim,
            Arc::clone(&vector),
        )?;
        let vector = vector.as_ref();

        #[cfg(test)]
        if self.fail_insert_after_append {
            self.fail_insert_after_append = false;
            return Err(Error::InvalidNode(node_index));
        }

        let Some(mut entry_point) = self.state.entry_point else {
            self.state.external_to_internal.insert_mut(id, node_index);
            self.state.entry_point = Some(node_index);
            self.state.entry_level = level;
            return Ok(());
        };
        let previous_entry_level = self.state.entry_level;

        let mut current_level = previous_entry_level;
        while current_level > level {
            entry_point = self
                .search_from_entry(entry_point, current_level, vector, 1, None)?
                .nearest;
            current_level -= 1;
        }

        current_level = level.min(previous_entry_level);
        loop {
            let required_entry_level = current_level.saturating_sub(1);
            entry_point = self.insert_layer(
                entry_point,
                node_index,
                current_level,
                required_entry_level,
                vector,
                rollback.as_deref_mut(),
            )?;
            if current_level == 0 {
                break;
            }
            current_level -= 1;
        }

        self.state.external_to_internal.insert_mut(id, node_index);
        if level > previous_entry_level {
            self.state.entry_point = Some(node_index);
            self.state.entry_level = level;
        }
        Ok(())
    }

    /// Searches for at most `k` neighbors, using `max(ef_search, k)` candidates.
    /// See [`HnswSnapshot::search`] for query validation and ranking.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>> {
        self.state.search(query, k)
    }

    /// Overrides the stored query width for one search, using `max(ef, k)`.
    pub fn search_with_ef(&self, query: &[f32], k: usize, ef: u16) -> Result<Vec<SearchHit>> {
        self.state.search_with_ef(query, k, ef)
    }

    /// Like [`Self::search`], replacing `hits` on success and leaving it empty
    /// on error. Reuse both buffers across calls, one pair per worker.
    pub fn search_into(
        &self,
        query: &[f32],
        k: usize,
        scratch: &mut SearchScratch,
        hits: &mut Vec<SearchHit>,
    ) -> Result<()> {
        self.search_with_ef_into(query, k, self.state.config.ef_search, scratch, hits)
    }

    /// Like [`Self::search_into`] with a one-call candidate width of `max(ef, k)`.
    pub fn search_with_ef_into(
        &self,
        query: &[f32],
        k: usize,
        ef: u16,
        scratch: &mut SearchScratch,
        hits: &mut Vec<SearchHit>,
    ) -> Result<()> {
        self.state.search_with_ef_into(query, k, ef, scratch, hits)
    }

    /// Inserts vectors sequentially and assigns dense external IDs starting at zero.
    ///
    /// For atomic publication with caller-supplied IDs, use [`Self::snapshot`]
    /// and [`HnswSnapshot::begin_batch`].
    ///
    /// This is a convenience for an **empty** index. The `i`th vector is
    /// inserted as ID `i`, so IDs are always `0..vectors.len()`. A second
    /// [`HnswIndex::build`], or `build` after any [`HnswIndex::insert`] that
    /// already used one of those IDs (including `insert(0, …)`), returns
    /// [`Error::DuplicateExternalId`]. When the collision is on the first
    /// assigned ID, the graph is unchanged. Use [`HnswIndex::insert`] to
    /// append with caller-chosen IDs.
    ///
    /// Vectors are checked the same way as [`HnswIndex::insert`].
    ///
    /// # Examples
    ///
    /// A second `build` is rejected and does not replace the existing graph:
    ///
    /// ```
    /// # use bifrost::{Config, Error, HnswIndex};
    /// let mut index = HnswIndex::new(Config {
    ///     dim: 2,
    ///     rng_seed: Some(1),
    ///     ..Config::default()
    /// })?;
    /// index.build(&[&[1.0, 0.0], &[0.0, 1.0]])?;
    /// assert_eq!(index.len(), 2);
    /// assert!(matches!(
    ///     index.build(&[&[1.0, 0.0]]),
    ///     Err(Error::DuplicateExternalId(0))
    /// ));
    /// assert_eq!(index.len(), 2);
    /// # Ok::<(), bifrost::Error>(())
    /// ```
    pub fn build(&mut self, vectors: &[&[f32]]) -> Result<()> {
        for (id, vector) in (0..).zip(vectors) {
            self.insert(id, vector)?;
        }
        Ok(())
    }

    /// Writes a validated `.hnsw` snapshot that can be searched later without
    /// re-inserting vectors. Uses v3 if all external IDs fit in `u32` and
    /// v4 otherwise. Readers that only support v3 cannot open v4 files.
    ///
    /// The write uses a same-directory temporary file, `sync_all`, and
    /// `rename`, so a crash mid-save cannot truncate a previous good file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::serialize::save_file(self, path)
    }

    pub(crate) fn max_external_id(&self) -> Option<ExternalId> {
        self.state.external_to_internal.last().map(|(&id, _)| id)
    }

    /// Number of inserted vectors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.state.graph.node_count() as usize
    }

    /// `true` when no vectors have been inserted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Internal index of the graph entry point, if the index is non-empty.
    ///
    /// `None` on an empty index. The first insert becomes the entry; a later
    /// insert replaces it only when assigned a strictly higher level.
    #[must_use]
    pub fn entry_point(&self) -> Option<NodeIndex> {
        self.state.entry_point
    }

    /// Assigned level of [`Self::entry_point`].
    ///
    /// `0` when the index is empty (`entry_point` is `None`).
    #[must_use]
    pub fn entry_level(&self) -> u8 {
        self.state.entry_level
    }

    /// Read-only view of this version of the graph.
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.state.graph
    }

    /// Number of allocated layers in the construction graph.
    #[must_use]
    pub fn layer_count(&self) -> u8 {
        self.state.graph.layer_count()
    }

    /// Metadata for a dense internal node, if it exists.
    #[must_use]
    pub fn node(&self, node_index: NodeIndex) -> Option<NodeMeta> {
        self.state.graph.node(node_index)
    }

    /// Outgoing neighbors of `node_index` at `level`.
    #[must_use]
    pub fn edges(&self, level: u8, node_index: NodeIndex) -> &[NodeIndex] {
        self.state.graph.edges(level, node_index)
    }

    /// Whether a directed edge exists from `source` to `destination` at `level`.
    #[must_use]
    pub fn has_edge(&self, level: u8, source: NodeIndex, destination: NodeIndex) -> bool {
        self.state.graph.has_edge(level, source, destination)
    }

    /// Outgoing degree of `node_index` at `level`.
    #[must_use]
    pub fn degree(&self, level: u8, node_index: NodeIndex) -> usize {
        self.state.graph.edges(level, node_index).len()
    }

    fn search_from_entry(
        &mut self,
        entry_point: NodeIndex,
        level: u8,
        vector: &[f32],
        ef: u32,
        excluded: Option<NodeIndex>,
    ) -> Result<SearchResult> {
        search_layer_excluding(
            &self.state.graph,
            entry_point,
            level,
            vector,
            ef,
            excluded,
            &mut self.visited,
        )
    }

    fn insert_layer(
        &mut self,
        entry_point: NodeIndex,
        node_index: NodeIndex,
        level: u8,
        required_entry_level: u8,
        vector: &[f32],
        mut rollback: Option<&mut InsertRollback>,
    ) -> Result<NodeIndex> {
        let max_neighbors = usize::from(self.state.config.new_node_neighbors(level));
        let candidates = self
            .search_from_entry(
                entry_point,
                level,
                vector,
                u32::from(self.state.config.ef_construction),
                Some(node_index),
            )?
            .candidates;
        let selected = select_neighbors_heuristic(&self.state.graph, &candidates, max_neighbors);
        for candidate in selected {
            if let Some(log) = &mut rollback {
                log.record(&self.state.graph, level, candidate.node_index);
            }
            self.state
                .graph
                .add_bidirectional_edge(level, node_index, candidate.node_index)?;
            self.prune_neighbors(level, candidate.node_index)?;
        }
        Ok(select_entry_point_for_level(
            &self.state.graph,
            &candidates,
            entry_point,
            required_entry_level,
        ))
    }

    fn prune_neighbors(&mut self, level: u8, node_index: NodeIndex) -> Result<()> {
        let max_degree = self.state.config.max_degree(level);
        let neighbors = self.state.graph.edges(level, node_index);
        // Never shrink to empty: `m == 0` is rejected, but a zero cap would
        // otherwise wipe an upper-layer reverse list after adding one edge.
        if max_degree == 0 || neighbors.len() <= max_degree {
            return Ok(());
        }

        let query = self.state.graph.vector(node_index);
        let scored = neighbors
            .iter()
            .copied()
            .map(|neighbor| Candidate {
                node_index: neighbor,
                distance: cosine_distance_unchecked(self.state.graph.vector(neighbor), query),
            })
            .collect::<Vec<_>>();
        let kept = select_neighbors_heuristic(&self.state.graph, &scored, max_degree)
            .into_iter()
            .map(|candidate| candidate.node_index);
        self.state.graph.set_edges(level, node_index, kept)?;
        #[cfg(test)]
        if self.fail_after_prune {
            self.fail_after_prune = false;
            return Err(Error::InvalidNode(node_index));
        }
        Ok(())
    }
}

impl HnswSnapshot {
    /// Starts an independent branch. Finishing it leaves the base unchanged.
    ///
    /// ```
    /// # use bifrost::{Config, HnswIndex};
    /// let mut index = HnswIndex::new(Config { dim: 2, ..Config::default() })?;
    /// index.insert(7, &[1.0, 0.0])?;
    /// let before = index.snapshot();
    /// let mut batch = before.begin_batch();
    /// batch.insert(1001, &[0.0, 1.0])?;
    /// batch.insert(1002, &[-1.0, 0.0])?;
    /// let after = batch.finish()?;
    /// assert_eq!(before.search(&[0.0, 1.0], 1)?[0].id, 7);
    /// assert_eq!(after.search(&[0.0, 1.0], 1)?[0].id, 1001);
    /// # Ok::<(), bifrost::Error>(())
    /// ```
    #[must_use]
    pub fn begin_batch(&self) -> HnswBatch {
        HnswBatch {
            pending: Ok(HnswIndex::from_snapshot(
                self.clone(),
                VisitedList::for_batch(),
            )),
        }
    }

    /// The parameters at capture time.
    #[must_use]
    pub fn config(&self) -> Config {
        self.config
    }

    /// Searches for at most `k` nearest neighbors to a normalized query vector.
    ///
    /// Layer 0 uses a candidate width of `max(ef_search, k)`. Call
    /// [`Self::search_with_ef`] to override the stored width for one query.
    /// Snapshots containing removed or superseded nodes use the live filter
    /// and possible linear fallback described in [`Self::search_filtered`].
    /// Query validation uses the captured [`Config::check_vectors`] setting.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<SearchHit>> {
        self.search_with_ef(query, k, self.config.ef_search)
    }

    /// Searches using an explicit layer-0 candidate width.
    ///
    /// The search width is `max(ef, k)`. The captured [`Config::ef_search`] is unchanged.
    pub fn search_with_ef(&self, query: &[f32], k: usize, ef: u16) -> Result<Vec<SearchHit>> {
        let mut hits = Vec::new();
        self.search_with_ef_into(query, k, ef, &mut SearchScratch::default(), &mut hits)?;
        Ok(hits)
    }

    /// Like [`Self::search`], replacing `hits` on success and leaving it empty
    /// on error. Reuse both buffers across calls, one pair per worker.
    pub fn search_into(
        &self,
        query: &[f32],
        k: usize,
        scratch: &mut SearchScratch,
        hits: &mut Vec<SearchHit>,
    ) -> Result<()> {
        self.search_with_ef_into(query, k, self.config.ef_search, scratch, hits)
    }

    /// Like [`Self::search_into`] with a one-call candidate width of `max(ef, k)`.
    pub fn search_with_ef_into(
        &self,
        query: &[f32],
        k: usize,
        ef: u16,
        scratch: &mut SearchScratch,
        hits: &mut Vec<SearchHit>,
    ) -> Result<()> {
        hits.clear();
        self.check_vector(query)?;
        if self.retired_len() != 0 {
            self.filtered(query, k, ef, |_| true, scratch, hits)?;
            return Ok(());
        }
        let candidates = search_knn(
            &self.graph,
            query,
            k,
            ef,
            (self.entry_point, self.entry_level),
            |_| true,
            &mut scratch.traversal,
        )?;
        hits_from_candidates(&self.graph, candidates, hits);
        Ok(())
    }

    /// Returns `min(k, eligible live IDs)` hits ordered by distance, then
    /// external ID. The graph breaks ties at the cutoff by node index, so
    /// ID ordering applies among the returned hits. The query-local predicate
    /// must give a stable answer for each ID and can be called twice.
    ///
    /// Hidden nodes can route the search but never occupy result slots.
    /// Ranking is approximate. A selective predicate can make the walk visit
    /// every reachable node. If it finds fewer than `min(k, self.len())`
    /// hits, an exact pass checks every live ID and scores each eligible
    /// vector. Use [`Self::search_filtered_with_stats`] to detect this pass.
    ///
    /// ```
    /// # use bifrost::{Config, HnswIndex};
    /// let mut index = HnswIndex::new(Config { dim: 2, ..Config::default() })?;
    /// index.insert(7, &[1.0, 0.0])?;
    /// index.insert(8, &[0.0, 1.0])?;
    /// let before = index.snapshot();
    /// let mut batch = before.begin_batch();
    /// batch.remove(7)?;
    /// batch.upsert(8, &[-1.0, 0.0])?;
    /// batch.insert(9, &[1.0, 0.0])?;
    /// let after = batch.finish()?;
    /// let query = [1.0, 0.0];
    /// let hits = after.search_filtered(&query, 1, |id| id != 9)?;
    /// assert_eq!((hits[0].id, hits[0].distance), (8, 2.0));
    /// assert_eq!(after.search(&query, 1)?[0].id, 9);
    /// assert_eq!(before.search(&query, 1)?[0].id, 7);
    /// # Ok::<(), bifrost::Error>(())
    /// ```
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        allow: impl Fn(ExternalId) -> bool,
    ) -> Result<Vec<SearchHit>> {
        Ok(self.search_filtered_with_stats(query, k, allow)?.hits)
    }

    /// Like [`Self::search_filtered`], also reporting whether the scan ran.
    pub fn search_filtered_with_stats(
        &self,
        query: &[f32],
        k: usize,
        allow: impl Fn(ExternalId) -> bool,
    ) -> Result<FilteredSearch> {
        self.check_vector(query)?;
        let mut hits = Vec::new();
        let used_fallback = self.filtered(
            query,
            k,
            self.config.ef_search,
            allow,
            &mut SearchScratch::default(),
            &mut hits,
        )?;
        Ok(FilteredSearch {
            hits,
            used_fallback,
        })
    }

    fn filtered(
        &self,
        query: &[f32],
        k: usize,
        ef: u16,
        allow: impl Fn(ExternalId) -> bool,
        scratch: &mut SearchScratch,
        hits: &mut Vec<SearchHit>,
    ) -> Result<bool> {
        let k = k.min(self.len());
        let all_live = self.retired_len() == 0;
        let candidates = search_knn(
            &self.graph,
            query,
            k,
            ef,
            (self.entry_point, self.entry_level),
            |node| {
                let id = self.graph.node(node).expect("valid graph node").external_id;
                (all_live || self.external_to_internal.get(&id) == Some(&node)) && allow(id)
            },
            &mut scratch.traversal,
        )?;
        let used_fallback = candidates.len() < k;
        if used_fallback {
            self.exact_filtered(query, k, allow, hits);
        } else {
            hits_from_candidates(&self.graph, candidates, hits);
        }
        Ok(used_fallback)
    }

    fn exact_filtered(
        &self,
        query: &[f32],
        k: usize,
        allow: impl Fn(ExternalId) -> bool,
        hits: &mut Vec<SearchHit>,
    ) {
        // The map visits only the latest version of each live ID. Recompute
        // the full top k so an unreachable nearer hit can displace a graph hit.
        for (&id, &node) in self.external_to_internal.iter() {
            if allow(id) {
                hits.push(SearchHit {
                    id,
                    distance: cosine_distance_unchecked(self.graph.vector(node), query),
                });
                // Keep the scan linear in the number of hits with O(k) space.
                if hits.len() == k.saturating_mul(2) {
                    hits.select_nth_unstable_by(k, SearchHit::compare);
                    hits.truncate(k);
                }
            }
        }
        hits.sort_unstable_by(SearchHit::compare);
        hits.truncate(k);
    }

    /// Number of live IDs. [`Graph::node_count`] also counts removed and
    /// superseded nodes, which remain available for routing.
    #[must_use]
    pub fn len(&self) -> usize {
        self.external_to_internal.size()
    }

    /// `true` when no IDs are live, even if the graph still has nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Physical entry point, which can still route searches after removal.
    /// `None` only if the graph has never had a node.
    #[must_use]
    pub fn entry_point(&self) -> Option<NodeIndex> {
        self.entry_point
    }

    /// Assigned level of [`Self::entry_point`].
    ///
    /// `0` when the physical graph is empty.
    #[must_use]
    pub fn entry_level(&self) -> u8 {
        self.entry_level
    }

    /// Physical graph, including removed and superseded nodes. Multiple
    /// nodes can have the same external ID after a replacement.
    #[must_use]
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Number of allocated layers in the construction graph.
    #[must_use]
    pub fn layer_count(&self) -> u8 {
        self.graph.layer_count()
    }

    /// Metadata for a dense internal node, if it exists.
    #[must_use]
    pub fn node(&self, node_index: NodeIndex) -> Option<NodeMeta> {
        self.graph.node(node_index)
    }

    /// Outgoing neighbors of `node_index` at `level`.
    #[must_use]
    pub fn edges(&self, level: u8, node_index: NodeIndex) -> &[NodeIndex] {
        self.graph.edges(level, node_index)
    }

    /// Whether a directed edge exists from `source` to `destination` at `level`.
    #[must_use]
    pub fn has_edge(&self, level: u8, source: NodeIndex, destination: NodeIndex) -> bool {
        self.graph.has_edge(level, source, destination)
    }

    /// Outgoing degree of `node_index` at `level`.
    #[must_use]
    pub fn degree(&self, level: u8, node_index: NodeIndex) -> usize {
        self.graph.edges(level, node_index).len()
    }

    fn check_dimension(&self, vector: &[f32]) -> Result<()> {
        let expected = usize::from(self.config.dim);
        if vector.len() != expected {
            return Err(Error::DimensionMismatch {
                expected,
                actual: vector.len(),
            });
        }
        Ok(())
    }

    fn check_vector(&self, vector: &[f32]) -> Result<()> {
        self.check_dimension(vector)?;
        crate::vector::validate_input_vector(vector, self.config.check_vectors)
    }
}

impl HnswBatch {
    /// Stages an insert. A live ID returns [`Error::DuplicateExternalId`].
    /// After [`Self::remove`] the ID is free for insertion again.
    ///
    /// Both insert and [`Self::upsert`] check dimensions, finiteness and unit
    /// norm even if [`Config::check_vectors`] is off. Any error aborts the batch.
    pub fn insert(&mut self, id: ExternalId, vector: &[f32]) -> Result<()> {
        self.write(id, vector, WriteMode::Insert)
    }

    /// Inserts a missing ID or replaces its live vector. Each successful call
    /// appends a node. Only the last write to this ID is visible unless removed.
    /// Previous nodes remain available for navigation.
    pub fn upsert(&mut self, id: ExternalId, vector: &[f32]) -> Result<()> {
        self.write(id, vector, WriteMode::Upsert)
    }

    /// Hides a live ID without unlinking its node. Returns `Ok(false)` for a
    /// missing or already removed ID. A failed batch repeats its first error.
    pub fn remove(&mut self, id: ExternalId) -> Result<bool> {
        match &mut self.pending {
            Ok(index) => Ok(index.state.external_to_internal.remove_mut(&id)),
            Err(error) => Err(repeat_insert_error(error)),
        }
    }

    fn write(&mut self, id: ExternalId, vector: &[f32], mode: WriteMode) -> Result<()> {
        if let Ok(index) = &mut self.pending {
            let result = index
                .state
                .check_dimension(vector)
                .and_then(|()| crate::vector::check_normalized_vector(vector))
                .and_then(|()| index.insert_validated(id, vector, mode, None));
            if let Err(error) = result {
                // Discard the entire branch before reporting the failure.
                self.pending = Err(error);
            }
        }
        self.pending
            .as_ref()
            .map(|_| ())
            .map_err(repeat_insert_error)
    }

    /// Returns the complete candidate snapshot or the first insertion error.
    /// The caller decides when to publish a successful candidate.
    pub fn finish(self) -> Result<HnswSnapshot> {
        self.pending.map(|index| index.state)
    }
}

// Keep the first error for finish(). Only the in-memory insertion errors
// need to be reproduced. Error as a whole contains a non-Clone io::Error.
fn repeat_insert_error(error: &Error) -> Error {
    match *error {
        Error::InvalidConfig(reason) => Error::InvalidConfig(reason),
        Error::DimensionMismatch { expected, actual } => {
            Error::DimensionMismatch { expected, actual }
        }
        Error::InvalidVector(reason) => Error::InvalidVector(reason),
        Error::DuplicateExternalId(id) => Error::DuplicateExternalId(id),
        Error::CapacityExceeded(limit) => Error::CapacityExceeded(limit),
        Error::InvalidNode(node) => Error::InvalidNode(node),
        Error::InvalidLayer(level) => Error::InvalidLayer(level),
        Error::InvalidMagic
        | Error::UnsupportedVersion { .. }
        | Error::CrcMismatch { .. }
        | Error::InvalidFile(_)
        | Error::Io(_) => unreachable!("in-memory inserts perform no file I/O"),
    }
}

/// Undo only the old lists visited by one insert. Each candidate occurs
/// once per layer. The ID and entry point change after all fallible work.
struct InsertRollback {
    node_count: usize,
    layer_count: u8,
    word_pos: u128,
    previous_edges: Vec<(u8, NodeIndex, Arc<Vec<NodeIndex>>)>,
}

impl InsertRollback {
    fn capture(index: &HnswIndex) -> Self {
        Self {
            node_count: index.len(),
            layer_count: index.layer_count(),
            word_pos: index.state.rng.0.get_word_pos(),
            previous_edges: Vec::new(),
        }
    }

    fn record(&mut self, graph: &Graph, level: u8, node: NodeIndex) {
        if let Some(edges) = graph.edge_list(level, node) {
            self.previous_edges.push((level, node, Arc::clone(edges)));
        }
    }

    fn restore(self, index: &mut HnswIndex) {
        for (level, node, edges) in self.previous_edges {
            index.state.graph.replace_edges(level, node, edges);
        }
        if index.len() > self.node_count {
            index.state.graph.pop_last_node(self.layer_count);
        }
        index.state.rng.0.set_word_pos(self.word_pos);
    }
}

fn random_level(rng: &mut ChaCha12Rng, max_level: u8, level_mult: f64) -> u8 {
    let mut level = 0;
    while level < max_level {
        if rng.random_bool(level_mult) {
            break;
        }
        level += 1;
    }
    level
}

fn select_entry_point_for_level(
    graph: &Graph,
    candidates: &[Candidate],
    fallback: NodeIndex,
    required_level: u8,
) -> NodeIndex {
    candidates
        .iter()
        .find_map(|candidate| {
            graph
                .node(candidate.node_index)
                .filter(|meta| meta.level >= required_level)
                .map(|_| candidate.node_index)
        })
        .unwrap_or(fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoadedHnsw, vector::cosine_distance_unchecked};

    fn config(dim: u16) -> Config {
        Config {
            dim,
            rng_seed: Some(1234),
            ..Config::default()
        }
    }

    fn unit_at(degrees: f32) -> [f32; 2] {
        let radians = degrees.to_radians();
        [radians.cos(), radians.sin()]
    }

    fn unit_diagonal() -> [f32; 2] {
        [
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ]
    }

    fn heuristic_index() -> HnswIndex {
        HnswIndex::new(Config {
            dim: 2,
            m: 2,
            ef_construction: 16,
            max_level: 1,
            level_mult: 1.0,
            rng_seed: Some(1),
            ..Config::default()
        })
        .unwrap()
    }

    #[test]
    fn insert_selects_neighbors_with_diversity_heuristic() {
        let mut index = heuristic_index();
        index.insert(0, &unit_at(5.0)).unwrap();
        index.insert(1, &unit_at(6.0)).unwrap();
        index.insert(2, &unit_at(-30.0)).unwrap();
        index.insert(3, &unit_at(0.0)).unwrap();
        assert_eq!(
            index.edges(0, 3),
            &[0, 2],
            "new node should keep diverse A and C, not nearest A and B"
        );
    }

    #[test]
    fn prune_selects_neighbors_with_the_same_heuristic() {
        let mut index = heuristic_index();
        index.insert(0, &unit_at(0.0)).unwrap();
        index.insert(1, &unit_at(5.0)).unwrap();
        index.insert(2, &unit_at(6.0)).unwrap();
        index.insert(3, &unit_at(7.0)).unwrap();
        index.insert(4, &unit_at(8.0)).unwrap();
        index.insert(5, &unit_at(-30.0)).unwrap();
        // Mmax0 = 4. After the sixth nearby insert the hub must shrink; the
        // shared Alg. 4 selector should prefer the opposite-side node over
        // keeping only the tight positive-side cluster.
        let hub = index.edges(0, 0);
        assert!(hub.len() <= index.config().max_degree(0));
        assert!(
            hub.contains(&5),
            "prune should keep diverse node 5; hub={hub:?}"
        );
    }

    #[test]
    fn insert_and_search() {
        let mut index = HnswIndex::new(config(4)).unwrap();
        index.insert(0, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        index.insert(1, &[0.0, 1.0, 0.0, 0.0]).unwrap();
        index.insert(2, &[0.0, 0.0, 1.0, 0.0]).unwrap();
        let results = index.search(&[0.9998, 0.02, 0.0, 0.0], 2).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, 0);
        assert!(results[0].distance < results[1].distance);
    }

    #[test]
    fn build_batch_and_search() {
        let diagonal = std::f32::consts::FRAC_1_SQRT_2;
        let vectors: [&[f32]; 4] = [
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[diagonal, diagonal, 0.0],
        ];
        let mut index = HnswIndex::new(config(3)).unwrap();
        index.build(&vectors).unwrap();
        assert_eq!(
            index.search(&[diagonal, diagonal, 0.0], 2).unwrap().len(),
            2
        );
    }

    /// Documented contract: `build` always assigns `0..n-1`, so a second
    /// `build` or `build` after `insert(0, …)` is `DuplicateExternalId` and
    /// leaves the graph unchanged. Callers who need to append use `insert`.
    #[test]
    fn build_on_non_empty_index_rejects_colliding_ids() {
        let mut index = HnswIndex::new(config(3)).unwrap();
        index.insert(0, &[1.0, 0.0, 0.0]).unwrap();
        assert!(matches!(
            index.build(&[&[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]]),
            Err(Error::DuplicateExternalId(0))
        ));
        assert_eq!(index.len(), 1);
        assert_eq!(index.search(&[1.0, 0.0, 0.0], 1).unwrap()[0].id, 0);

        let mut built = HnswIndex::new(config(3)).unwrap();
        built.build(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]]).unwrap();
        assert!(matches!(
            built.build(&[&[0.0, 0.0, 1.0]]),
            Err(Error::DuplicateExternalId(0))
        ));
        assert_eq!(built.len(), 2);
        assert_eq!(built.search(&[0.0, 1.0, 0.0], 1).unwrap()[0].id, 1);
    }

    #[test]
    fn empty_and_single_vector_indexes() {
        let mut index = HnswIndex::new(config(4)).unwrap();
        assert!(index.search(&[1.0, 0.0, 0.0, 0.0], 5).unwrap().is_empty());
        index.insert(7, &[1.0, 0.0, 0.0, 0.0]).unwrap();
        let result = index.search(&[1.0, 0.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(result[0].id, 7);
        assert!(result[0].distance.abs() < 0.001);
    }

    #[test]
    fn hits_from_candidates_reuse_distance_and_tie_break_by_id() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(20, &[1.0, 0.0]).unwrap();
        index.insert(10, &[0.0, 1.0]).unwrap();
        // Plant distances that a cosine recompute against either stored
        // vector would not produce (self-distance 0, orthogonal 1).
        let mut hits = Vec::new();
        hits_from_candidates(
            index.graph(),
            &[
                Candidate {
                    node_index: 0,
                    distance: 0.5,
                },
                Candidate {
                    node_index: 1,
                    distance: 0.5,
                },
            ],
            &mut hits,
        );
        assert_eq!(
            hits,
            [
                SearchHit {
                    id: 10,
                    distance: 0.5,
                },
                SearchHit {
                    id: 20,
                    distance: 0.5,
                },
            ]
        );
    }

    #[test]
    fn cosine_distance_ranking_is_correct() {
        let mut index = HnswIndex::new(config(4)).unwrap();
        for (id, vector) in [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ]
        .iter()
        .enumerate()
        {
            index.insert(id as u64, vector).unwrap();
        }
        let result = index.search(&[1.0, 0.0, 0.0, 0.0], 4).unwrap();
        assert_eq!(result.first().unwrap().id, 0);
        assert_eq!(result.last().unwrap().id, 3);
    }

    #[test]
    fn sparse_and_duplicate_external_ids() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(100, &[1.0, 0.0]).unwrap();
        index.insert(5_000, &[0.0, 1.0]).unwrap();
        assert_eq!(index.search(&[0.0, 1.0], 1).unwrap()[0].id, 5_000);
        assert!(matches!(
            index.insert(100, &[1.0, 0.0]),
            Err(Error::DuplicateExternalId(100))
        ));
    }

    #[test]
    fn seeded_indexes_have_identical_node_levels() {
        let mut left = HnswIndex::new(config(2)).unwrap();
        let mut right = HnswIndex::new(config(2)).unwrap();
        for (id, vector) in [[1.0, 0.0], [0.0, 1.0], unit_diagonal(), [-1.0, 0.0]]
            .iter()
            .enumerate()
        {
            left.insert(id as u64, vector).unwrap();
            right.insert(id as u64, vector).unwrap();
        }
        assert_eq!(left.len(), right.len());
        for node in 0..left.len() as NodeIndex {
            assert_eq!(left.node(node), right.node(node));
        }
    }

    #[test]
    fn level_multiplier_extremes_are_deterministic() {
        let mut rng = ChaCha12Rng::seed_from_u64(1);
        assert_eq!(random_level(&mut rng, 8, 0.0), 8);
        assert_eq!(random_level(&mut rng, 8, 1.0), 0);
    }

    #[test]
    fn popular_node_degree_stays_within_mmax() {
        let config = Config {
            dim: 2,
            m: 4,
            ef_construction: 32,
            max_level: 4,
            level_mult: 1.0,
            rng_seed: Some(1),
            ..Config::default()
        };
        let mut index = HnswIndex::new(config).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        for id in 1..=48 {
            let angle = 0.02 * id as f32;
            index.insert(id, &[angle.cos(), angle.sin()]).unwrap();
        }

        let max0 = config.max_degree(0);
        assert_eq!(max0, 8);
        let hub_neighbors = index.edges(0, 0);
        assert!(
            hub_neighbors.len() <= max0,
            "hub degree {} exceeded Mmax0 {max0}",
            hub_neighbors.len()
        );
        assert!(
            !hub_neighbors.is_empty(),
            "hub should remain connected after nearby inserts"
        );

        for node in 0..index.len() as NodeIndex {
            let meta = index.node(node).unwrap();
            for level in 0..=meta.level {
                let degree = index.degree(level, node);
                let cap = config.max_degree(level);
                assert!(
                    degree <= cap,
                    "node {node} level {level} degree {degree} exceeded {cap}"
                );
            }
        }

        #[cfg(not(miri))]
        {
            let path = std::env::temp_dir().join(format!(
                "bifrost-hub-degree-{}-{}.hnsw",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            index.save(&path).unwrap();
            let loaded = LoadedHnsw::open(&path).unwrap();
            let loaded_hub: Vec<_> = loaded.edges(0, 0).iter().collect();
            assert_eq!(loaded_hub, hub_neighbors);
            assert!(loaded_hub.len() <= max0);
            drop(loaded);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn prune_does_not_remove_reverse_of_dropped_edge() {
        const DIM: usize = 8;
        let config = Config {
            dim: DIM as u16,
            m: 2,
            ef_construction: 32,
            max_level: 1,
            level_mult: 1.0,
            rng_seed: Some(1),
            ..Config::default()
        };
        let mut index = HnswIndex::new(config).unwrap();
        let mut hub = vec![0.0; DIM];
        hub[0] = 1.0;
        index.insert(0, &hub).unwrap();
        // Near-orthogonal perturbations keep every insert closer to the hub
        // than to the other leaves, so reverse edges concentrate on node 0.
        for id in 1..=12 {
            let mut vector = vec![0.0; DIM];
            vector[0] = 1.0;
            vector[1 + ((id as usize - 1) % (DIM - 1))] = 0.02 * id as f32;
            let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
            for value in &mut vector {
                *value /= norm;
            }
            index.insert(id, &vector).unwrap();
        }

        let hub_neighbors = index.edges(0, 0);
        assert!(hub_neighbors.len() <= config.max_degree(0));
        let dropped = (1..index.len() as NodeIndex)
            .find(|&node| !hub_neighbors.contains(&node) && index.has_edge(0, node, 0));
        assert!(
            dropped.is_some(),
            "expected a dropped peer that still points at the hub; hub neighbors={hub_neighbors:?}"
        );
    }

    #[test]
    fn zero_m_is_rejected_and_m_one_does_not_wipe_neighbors() {
        assert!(matches!(
            HnswIndex::new(Config {
                dim: 2,
                m: 0,
                rng_seed: Some(1),
                ..Config::default()
            }),
            Err(Error::InvalidConfig(_))
        ));

        let config = Config {
            dim: 2,
            m: 1,
            ef_construction: 16,
            max_level: 1,
            level_mult: 0.0,
            rng_seed: Some(1),
            ..Config::default()
        };
        let mut index = HnswIndex::new(config).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        for id in 1..=12 {
            let angle = 0.1 * id as f32;
            index.insert(id, &[angle.cos(), angle.sin()]).unwrap();
        }

        let mut connected = 0;
        for node in 0..index.len() as NodeIndex {
            assert!(index.degree(0, node) <= config.max_degree(0));
            let upper = index.degree(1, node);
            assert!(upper <= config.max_degree(1));
            connected += usize::from(upper > 0);
        }
        assert!(
            connected >= 2,
            "m=1 reverse links should be kept, not wiped to empty"
        );
    }

    #[test]
    fn config_accessor_copy_cannot_change_prune_cap() {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            m: 4,
            level_mult: 1.0,
            rng_seed: Some(3),
            ..Config::default()
        })
        .unwrap();
        let mut snapshot = index.config();
        snapshot.m = 1;
        index.set_ef_search(8).unwrap();
        assert_eq!(snapshot.m, 1);
        assert_eq!(index.config().m, 4);
        assert_eq!(index.config().ef_search, 8);

        index.insert(0, &[1.0, 0.0]).unwrap();
        for id in 1..=20 {
            let angle = 0.04 * id as f32;
            index.insert(id, &[angle.cos(), angle.sin()]).unwrap();
        }
        assert!(index.degree(0, 0) <= 8);
        assert!(index.degree(0, 0) > 2);
    }

    #[test]
    fn upper_layer_degree_is_capped_at_m() {
        let config = Config {
            dim: 2,
            m: 4,
            ef_construction: 32,
            max_level: 1,
            level_mult: 0.0,
            rng_seed: Some(2),
            ..Config::default()
        };
        let mut index = HnswIndex::new(config).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        for id in 1..=40 {
            let angle = 0.03 * id as f32;
            index.insert(id, &[angle.cos(), angle.sin()]).unwrap();
        }

        let max1 = config.max_degree(1);
        assert_eq!(max1, 4);
        assert!(index.degree(1, 0) <= max1);
        for node in 0..index.len() as NodeIndex {
            assert!(index.degree(1, node) <= max1);
            assert!(index.degree(0, node) <= config.max_degree(0));
        }
    }

    #[test]
    fn graph_edges_respect_node_levels() {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            max_level: 4,
            rng_seed: Some(4),
            ..Config::default()
        })
        .unwrap();
        for (id, vector) in [[1.0, 0.0], [0.0, 1.0], unit_diagonal(), [-1.0, 0.0]]
            .iter()
            .enumerate()
        {
            index.insert(id as u64, vector).unwrap();
        }
        for level in 0..index.layer_count() {
            for node in 0..index.len() as NodeIndex {
                let meta = index.node(node).unwrap();
                if meta.level < level {
                    assert!(index.edges(level, node).is_empty());
                }
                for &neighbor in index.edges(level, node) {
                    assert!(index.node(neighbor).unwrap().level >= level);
                }
            }
        }
    }

    #[test]
    fn set_ef_search_rejects_zero() {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            rng_seed: Some(1),
            ..Config::default()
        })
        .unwrap();
        assert!(matches!(
            HnswIndex::new(Config {
                dim: 2,
                ef_construction: 0,
                ..Config::default()
            }),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            HnswIndex::new(Config {
                dim: 2,
                ef_search: 0,
                ..Config::default()
            }),
            Err(Error::InvalidConfig(_))
        ));
        assert!(matches!(
            index.set_ef_search(0),
            Err(Error::InvalidConfig(_))
        ));
        assert_eq!(index.config().ef_search, Config::default().ef_search);
    }

    #[test]
    fn set_ef_search_applies_at_query_time() {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            ef_search: 1,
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
        assert_eq!(index.config().ef_search, 1);
        index.set_ef_search(4).unwrap();
        assert_eq!(index.config().ef_search, 4);
        let hits = index.search(&[1.0, 0.0], 4).unwrap();
        assert_eq!(hits.len(), 4);
        assert_eq!(hits[0].id, 0);
        assert_eq!(index.config().dim, 2);
        assert_eq!(index.graph().node_count(), index.len() as NodeIndex);
        assert_eq!(index.degree(0, 0), index.edges(0, 0).len());
    }

    #[test]
    fn dimension_mismatches_return_errors() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        assert!(matches!(
            index.insert(0, &[1.0]),
            Err(Error::DimensionMismatch { .. })
        ));
        assert!(matches!(
            index.search(&[1.0], 1),
            Err(Error::DimensionMismatch { .. })
        ));
        index.set_check_vectors(true);
        assert!(matches!(
            index.insert(0, &[f32::NAN]),
            Err(Error::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn check_vectors_rejects_non_finite_and_unnormalized() {
        let mut index = HnswIndex::new(Config {
            dim: 2,
            check_vectors: true,
            rng_seed: Some(1),
            ..Config::default()
        })
        .unwrap();
        assert!(matches!(
            index.insert(0, &[f32::NAN, 0.0]),
            Err(Error::InvalidVector(_))
        ));
        assert!(matches!(
            index.insert(0, &[f32::INFINITY, 0.0]),
            Err(Error::InvalidVector(_))
        ));
        assert!(matches!(
            index.insert(0, &[2.0, 0.0]),
            Err(Error::InvalidVector(_))
        ));
        assert!(index.is_empty());

        index.insert(0, &[1.0, 0.0]).unwrap();
        assert_eq!(index.search(&[1.0, 0.0], 1).unwrap()[0].id, 0);
        index.insert(1, &[1.009, 0.0]).unwrap();
        assert!(matches!(
            index.search(&[f32::NAN, 0.0], 1),
            Err(Error::InvalidVector(_))
        ));
        assert!(matches!(
            index.search(&[0.0, 0.0], 1),
            Err(Error::InvalidVector(_))
        ));
        assert_eq!(index.search(&[1.0, 0.0], 2).unwrap().len(), 2);

        index.set_check_vectors(false);
        assert!(!index.config().check_vectors);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "unit-normalized")]
    fn debug_builds_assert_unnormalized_insert() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        let _ = index.insert(0, &[2.0, 0.0]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "unit-normalized")]
    fn debug_builds_assert_non_finite_search() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        let _ = index.search(&[f32::NAN, 0.0], 1);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn release_builds_accept_unnormalized_unless_check_vectors() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(0, &[2.0, 0.0]).unwrap();
        assert_eq!(index.search(&[2.0, 0.0], 1).unwrap()[0].id, 0);
        index.set_check_vectors(true);
        assert!(matches!(
            index.insert(1, &[2.0, 0.0]),
            Err(Error::InvalidVector(_))
        ));
        assert!(matches!(
            index.search(&[f32::INFINITY, 0.0], 1),
            Err(Error::InvalidVector(_))
        ));
    }

    #[derive(Debug, PartialEq)]
    struct IndexSnapshot {
        len: usize,
        entry_point: Option<NodeIndex>,
        entry_level: u8,
        ids: Vec<ExternalId>,
        mapping: RedBlackTreeMapSync<ExternalId, NodeIndex>,
        edges: Vec<(u8, NodeIndex, Vec<NodeIndex>)>,
        vectors: Vec<f32>,
        offsets: Vec<u32>,
    }

    fn snapshot(index: &HnswIndex) -> IndexSnapshot {
        let edges = (0..index.len() as NodeIndex)
            .flat_map(|node| {
                let top = index.node(node).map_or(0, |meta| meta.level);
                (0..=top).map(move |level| (level, node, index.edges(level, node).to_vec()))
            })
            .collect();
        IndexSnapshot {
            len: index.len(),
            entry_point: index.state.entry_point,
            entry_level: index.state.entry_level,
            ids: index.graph().nodes().map(|node| node.external_id).collect(),
            mapping: index.state.external_to_internal.clone(),
            edges,
            vectors: index.graph().vectors().copied().collect(),
            offsets: index
                .graph()
                .nodes()
                .map(|node| node.vector_offset)
                .collect(),
        }
    }

    fn assert_id_absent(index: &HnswIndex, id: ExternalId) {
        assert!(!index.state.external_to_internal.contains_key(&id));
        assert!(index.graph().nodes().all(|node| node.external_id != id));
        let hits = index.search(&[1.0, 0.0], index.len().max(1)).unwrap();
        assert!(hits.iter().all(|hit| hit.id != id));
    }

    #[test]
    fn failed_first_insert_leaves_empty_index() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.fail_insert_after_append = true;
        assert!(matches!(
            index.insert(1, &[1.0, 0.0]),
            Err(Error::InvalidNode(_))
        ));
        assert!(index.is_empty());
        assert!(index.state.entry_point.is_none());
        assert!(index.state.external_to_internal.is_empty());
        index.insert(1, &[1.0, 0.0]).unwrap();
        assert_eq!(index.search(&[1.0, 0.0], 1).unwrap()[0].id, 1);
    }

    #[test]
    fn failed_insert_after_append_can_be_retried() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        index.insert(1, &[0.0, 1.0]).unwrap();
        let before = snapshot(&index);

        index.fail_insert_after_append = true;
        assert!(matches!(
            index.insert(7, &unit_diagonal()),
            Err(Error::InvalidNode(_))
        ));
        assert_eq!(snapshot(&index), before);
        assert_id_absent(&index, 7);

        index.insert(7, &unit_diagonal()).unwrap();
        assert_eq!(index.search(&unit_diagonal(), 1).unwrap()[0].id, 7);
        assert_eq!(index.len(), before.len + 1);
    }

    #[test]
    fn failed_descent_rolls_back_appended_node() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        let before = snapshot(&index);
        index.state.entry_point = Some(99);
        assert!(matches!(
            index.insert(1, &[0.0, 1.0]),
            Err(Error::InvalidNode(99))
        ));
        assert_eq!(index.len(), before.len);
        assert!(index.graph().vectors().copied().eq(before.vectors));
        assert_eq!(index.state.external_to_internal, before.mapping);
        assert!(!index.state.external_to_internal.contains_key(&1));
        assert!(index.graph().nodes().all(|node| node.external_id != 1));
        assert_eq!(index.state.entry_point, Some(99));

        index.state.entry_point = before.entry_point;
        index.insert(1, &[0.0, 1.0]).unwrap();
        assert_eq!(index.search(&[0.0, 1.0], 1).unwrap()[0].id, 1);
    }

    #[test]
    fn failed_insert_after_prune_restores_adjacency() {
        let mut index = heuristic_index();
        index.insert(0, &unit_at(0.0)).unwrap();
        index.insert(1, &unit_at(80.0)).unwrap();
        index.insert(2, &unit_at(-80.0)).unwrap();
        index.insert(3, &unit_at(30.0)).unwrap();
        index.insert(4, &unit_at(-30.0)).unwrap();
        let before = snapshot(&index);

        assert_eq!(index.degree(0, 0), index.config().max_degree(0));
        index.fail_after_prune = true;
        assert!(matches!(
            index.insert(9, &unit_at(10.0)),
            Err(Error::InvalidNode(_))
        ));
        assert_eq!(snapshot(&index), before);
        assert_id_absent(&index, 9);

        index.insert(9, &unit_at(10.0)).unwrap();
        assert!(
            index
                .search(&unit_at(10.0), 1)
                .unwrap()
                .iter()
                .any(|hit| hit.id == 9)
        );
        assert!(index.degree(0, 0) <= index.config().max_degree(0));
    }

    #[test]
    fn a_partial_graph_result_is_replaced_by_the_exact_top_k() -> Result<()> {
        let mut index = HnswIndex::new(Config {
            level_mult: 1.0,
            ..config(2)
        })?;
        for (id, angle) in [(9, 180.0), (6, 40.0), (8, 10.0), (3, 30.0), (1, 0.0)] {
            index.insert(id, &unit_at(angle))?;
        }
        // Only the worst match is reachable from the entry.
        index.state.graph.set_edges(0, 0, [])?;
        let query = unit_at(0.0);
        let snapshot = index.snapshot();
        assert_eq!(snapshot.search(&query, 2)?[0].id, 9);
        let result = snapshot.search_filtered_with_stats(&query, 2, |_| true)?;
        assert!(result.used_fallback);
        assert_eq!(result.hits.iter().map(|h| h.id).collect::<Vec<_>>(), [1, 8]);
        Ok(())
    }

    #[test]
    fn failure_after_reverse_prune_aborts_the_entire_branch() {
        let mut index = heuristic_index();
        for (id, angle) in [0.0, 80.0, -80.0, 30.0].into_iter().enumerate() {
            index.insert(id as u64, &unit_at(angle)).unwrap();
        }
        let base = index.snapshot();
        let before = snapshot(&index);
        for replace in [false, true] {
            let mut batch = base.begin_batch();
            batch.insert(4, &unit_at(-30.0)).unwrap();
            let pending = batch.pending.as_mut().unwrap();
            assert_eq!(pending.degree(0, 0), pending.config().max_degree(0));
            pending.fail_after_prune = true;
            let result = if replace {
                batch.upsert(0, &unit_at(10.0))
            } else {
                batch.insert(9, &unit_at(10.0))
            };
            let Err(Error::InvalidNode(node)) = result else {
                panic!("expected failure after pruning the reverse list");
            };
            assert!(matches!(batch.finish(), Err(Error::InvalidNode(found)) if found == node));
            assert_eq!(
                snapshot(&HnswIndex::from_snapshot(base.clone(), VisitedList::new())),
                before
            );
        }

        let mut retry = base.begin_batch();
        for (id, angle) in [(4, -30.0), (9, 10.0)] {
            retry.insert(id, &unit_at(angle)).unwrap();
            index.insert(id, &unit_at(angle)).unwrap();
        }
        assert_eq!(
            snapshot(&HnswIndex::from_snapshot(
                retry.finish().unwrap(),
                VisitedList::new()
            )),
            snapshot(&index)
        );
    }

    #[test]
    fn snapshots_and_batches_reuse_old_allocations() {
        let mut index = HnswIndex::new(Config {
            m: 4,
            level_mult: 0.5,
            ..config(8)
        })
        .unwrap();
        for id in 0..257 {
            index
                .insert(id, &deterministic_unit_vector(id as usize, 8))
                .unwrap();
        }
        let base = index.snapshot();
        let mut batch = base.begin_batch();
        let pending = &batch.pending.as_ref().unwrap().state;
        assert!(
            base.external_to_internal
                .ptr_eq(&index.state.external_to_internal)
        );
        assert!(
            base.external_to_internal
                .ptr_eq(&pending.external_to_internal)
        );
        for node in 0..base.graph.node_count() {
            assert!(std::ptr::eq(
                index.graph().edge_list(0, node).unwrap(),
                pending.graph.edge_list(0, node).unwrap(),
            ));
        }

        batch
            .insert(9000, &deterministic_unit_vector(257, 8))
            .unwrap();
        let after = batch.finish().unwrap();
        let mut shared_lists = 0;
        let mut detached_lists = 0;
        for node in 0..base.graph.node_count() {
            assert!(std::ptr::eq(
                base.graph.vector(node),
                after.graph.vector(node)
            ));
            let meta = base.node(node).unwrap();
            assert!(std::ptr::eq(
                base.external_to_internal.get(&meta.external_id).unwrap(),
                after.external_to_internal.get(&meta.external_id).unwrap(),
            ));
            for level in 0..=meta.level {
                let old = base.graph.edge_list(level, node).unwrap();
                let new = after.graph.edge_list(level, node).unwrap();
                if Arc::ptr_eq(old, new) {
                    shared_lists += 1;
                } else {
                    detached_lists += 1;
                }
            }
        }
        let top = after.node(257).unwrap().level;
        let max_touched: usize = (0..=top)
            .map(|level| usize::from(base.config.new_node_neighbors(level)))
            .sum();
        assert!(detached_lists > 0 && detached_lists <= max_touched);
        assert!(shared_lists > detached_lists);
    }

    #[test]
    fn failed_reverse_edge_does_not_leave_one_sided_link() {
        let mut index = HnswIndex::new(config(2)).unwrap();
        index.insert(0, &[1.0, 0.0]).unwrap();
        index.insert(1, &[0.0, 1.0]).unwrap();
        let before = snapshot(&index);

        index.state.graph.fail_next_add_edge_from(0);
        assert!(matches!(
            index.insert(2, &unit_diagonal()),
            Err(Error::InvalidNode(0))
        ));
        assert_eq!(snapshot(&index), before);
        assert_id_absent(&index, 2);
        assert!(!index.has_edge(0, 0, 2));
        assert!(!index.has_edge(0, 2, 0));

        index.insert(2, &unit_diagonal()).unwrap();
        assert_eq!(index.search(&unit_diagonal(), 1).unwrap()[0].id, 2);
    }

    fn deterministic_unit_vector(seed: usize, dim: usize) -> Vec<f32> {
        let mut vector = (0..dim)
            .map(|dimension| {
                let value = ((seed + 1) * (dimension + 3)) as f32;
                (value * 0.173).sin() + (value * 0.071).cos()
            })
            .collect::<Vec<_>>();
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        for value in &mut vector {
            *value /= norm;
        }
        vector
    }

    fn recall_at_k(config: Config, count: usize, query_count: usize, k: usize) -> f32 {
        let dim = usize::from(config.dim);
        let vectors = (0..count)
            .map(|seed| deterministic_unit_vector(seed, dim))
            .collect::<Vec<_>>();
        let mut index = HnswIndex::new(config).unwrap();
        for (id, vector) in vectors.iter().enumerate() {
            index.insert(id as u64, vector).unwrap();
        }

        let mut recalled = 0;
        for query_index in 0..query_count {
            let query = deterministic_unit_vector(10_000 + query_index, dim);
            let approximate = index
                .search(&query, k)
                .unwrap()
                .into_iter()
                .map(|hit| hit.id)
                .collect::<Vec<_>>();
            let mut exact = vectors
                .iter()
                .enumerate()
                .map(|(id, vector)| (id as u64, cosine_distance_unchecked(vector, &query)))
                .collect::<Vec<_>>();
            exact.sort_by(|left, right| {
                left.1
                    .total_cmp(&right.1)
                    .then_with(|| left.0.cmp(&right.0))
            });
            recalled += exact
                .iter()
                .take(k)
                .filter(|(id, _)| approximate.contains(id))
                .count();
        }
        recalled as f32 / (query_count * k) as f32
    }

    #[test]
    fn deterministic_recall_at_ten_exceeds_baseline() {
        let recall = recall_at_k(
            Config {
                dim: 16,
                rng_seed: Some(7),
                ..Config::default()
            },
            256,
            20,
            10,
        );
        assert!(recall >= 0.95, "recall@10 regressed to {recall:.3}");
    }

    #[cfg(not(miri))]
    #[test]
    fn larger_seeded_graph_keeps_high_recall_at_ten() {
        // Default 256×16-d / M=16 / ef=100 still scores 1.0. This larger
        // graph with M=8 and ef_search=32 scores ~0.96, so the 0.90 floor
        // actually moves when neighbor selection or connectivity regresses.
        let recall = recall_at_k(
            Config {
                dim: 32,
                m: 8,
                ef_construction: 64,
                ef_search: 32,
                level_mult: Config::level_mult_for_m(8),
                rng_seed: Some(7),
                ..Config::default()
            },
            1024,
            32,
            10,
        );
        assert!(recall >= 0.90, "recall@10 regressed to {recall:.3}");
    }
}
