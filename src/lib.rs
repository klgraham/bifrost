//! Compact Hierarchical Navigable Small World (HNSW) index for unit `f32` vectors.
//!
//! The crates.io package is `bifrost-index`. The library crate path is `bifrost`,
//! so callers and doctests import `bifrost::{Config, HnswIndex, ...}`.
//!
//! # Overview
//!
//! [`HnswIndex`] builds a graph by incremental [`HnswIndex::insert`] (or a
//! one-shot [`HnswIndex::build`] on an empty index). [`HnswIndex::search`]
//! returns approximate nearest neighbors under cosine distance. Construction
//! parameters such as [`Config::m`] and [`Config::dim`] are fixed at
//! [`HnswIndex::new`]. Query width is `max(ef_search, k)` on both
//! [`HnswIndex::search`] and [`LoadedHnsw::search`]; [`HnswIndex::search_with_ef`]
//! and [`LoadedHnsw::search_with_ef`] override the stored candidate width for
//! one query.
//!
//! # In-memory snapshots
//!
//! [`HnswIndex::snapshot`] captures a searchable [`HnswSnapshot`] in O(1).
//! Use [`HnswSnapshot::begin_batch`] to insert, [replace](HnswBatch::upsert)
//! or [remove](HnswBatch::remove) vectors by external ID.
//! [`HnswBatch::finish`] returns an independent candidate for the application
//! to publish. Readers keep their original graph, including reverse links.
//! A failed or dropped batch publishes nothing. [`HnswSnapshot::search_filtered`]
//! applies a query-local predicate and can scan live vectors to fill short results.
//! [`HnswSnapshot::begin_compaction`] rebuilds the live graph in caller-sized
//! steps. Check the source is still current before publishing the result.
//!
//! # Distance contract
//!
//! Insert and search treat vectors as unit-normalized `f32`. Cosine distance
//! is `1 - dot` and does not renormalize. Public [`vector::dot`],
//! [`vector::cosine_distance`], and [`vector::cosine_similarity`] return
//! [`Error::DimensionMismatch`] when the arguments have different lengths.
//! Insert and search `debug_assert` finite, near-unit vectors;
//! [`Config::check_vectors`] returns [`Error::InvalidVector`] for the same
//! failures. [`HnswBatch::insert`] and [`HnswBatch::upsert`] always check the input.
//!
//! # Persistence
//!
//! [`HnswIndex::save`] writes a `.hnsw` v3 snapshot if all IDs fit in `u32`
//! and v4 otherwise. [`load_file`] and [`LoadedHnsw::open`] map both versions
//! for in-place search. Valid v2 files are rewritten to v3 on load.
//! Do not mutate a mapped file while [`LoadedHnsw`] lives.
//!
//! # Limits
//!
//! Logical removal, replacement and filtering are scoped to in-memory
//! snapshots. Both file layouts store a single node per [`ExternalId`] (`u64`).
//! Graph positions, vector offsets and neighbors remain `u32`.
//! [`HnswIndex::build`] assigns IDs `0..n-1` and is a convenience for an
//! empty index; a second `build` or any colliding ID returns
//! [`Error::DuplicateExternalId`].
//!
//! # Examples
//!
//! ```
//! use bifrost::{load_file, Config, HnswIndex};
//!
//! let mut index = HnswIndex::new(Config {
//!     dim: 4,
//!     rng_seed: Some(42),
//!     ..Config::default()
//! })?;
//! let old_id: u32 = 100;
//! let record_id = (1_u64 << 32) + u64::from(old_id);
//! index.insert(record_id, &[1.0, 0.0, 0.0, 0.0])?;
//! index.insert(u64::from(old_id), &[0.0, 1.0, 0.0, 0.0])?;
//! let hits = index.search(&[1.0, 0.0, 0.0, 0.0], 10)?;
//! assert_eq!(hits[0].id, record_id);
//!
//! let path = std::env::temp_dir().join(format!(
//!     "bifrost-overview-{}.hnsw",
//!     std::process::id()
//! ));
//! index.save(&path)?;
//! let loaded = load_file(&path)?;
//! assert_eq!(loaded.header().version, 4);
//! assert_eq!(loaded.search(&[1.0, 0.0, 0.0, 0.0], 1)?[0].id, record_id);
//! # let _ = std::fs::remove_file(&path);
//! # Ok::<(), bifrost::Error>(())
//! ```

#![forbid(unsafe_op_in_unsafe_fn)]

mod config;
mod error;
mod graph;
mod index;
mod layer;
mod serialize;
pub mod vector;

pub use config::Config;
pub use error::{Error, Result};
pub use graph::{ExternalId, Graph, NodeIndex, NodeMeta};
pub use index::{FilteredSearch, HnswBatch, HnswCompaction, HnswIndex, HnswSnapshot, SearchHit};
pub use layer::SearchScratch;
pub use serialize::{EdgeView, Header, LoadedHnsw, MAGIC, VERSION, VectorView, load_file};
