# Bifrost

Bifrost is a Rust crate for approximate nearest-neighbor search. It keeps
unit-normalized embeddings in an HNSW graph and returns the closest caller IDs
it can find. Use it when you want ANN inside a Rust process: incremental insert,
cosine-distance search, and memory-mapped `.hnsw` snapshots. There is no server,
CLI, or network protocol.

The algorithm is Hierarchical Navigable Small World,
HNSW. Call `HnswIndex`. Tune `m`, `ef_construction`, and `ef_search`. Save
`.hnsw` files that still carry the `HNSW` magic. Those names are the algorithm,
not a second product name.

## Install

The crates.io package is `bifrost-index`. The Rust crate path stays `bifrost`.

```bash
cargo add bifrost-index
```

```rust
use bifrost::{Config, HnswIndex};
```

`bifrost` is already taken on crates.io. The GitHub repo is still
[klgraham/bifrost](https://github.com/klgraham/bifrost). To depend on git
instead:

```toml
[dependencies]
bifrost-index = { git = "https://github.com/klgraham/bifrost" }
```

Rust 1.87 or newer.

## Usage

```rust
use bifrost::{Config, HnswIndex};

fn main() -> bifrost::Result<()> {
    let mut index = HnswIndex::new(Config {
        dim: 4,
        m: 16,
        ef_construction: 200,
        ef_search: 100,
        rng_seed: Some(42),
        ..Config::default()
    })?;

    index.insert(100, &[1.0, 0.0, 0.0, 0.0])?;
    index.insert(5_000, &[0.0, 1.0, 0.0, 0.0])?;

    let hits = index.search(&[0.9998, 0.02, 0.0, 0.0], 10)?;
    assert_eq!(hits[0].id, 100);
    Ok(())
}
```

`m`, `ef_construction`, and `ef_search` must be greater than zero.
`HnswIndex::new` captures the construction parameters. `set_ef_search` is the
supported way to change the stored query width later. `search` uses
`max(ef_search, k)`, so a request larger than `ef_search` can still return up
to `k` hits. `search_with_ef` overrides the width for one query.

For repeated queries on an `HnswIndex`, `HnswSnapshot` or `LoadedHnsw`, keep
one pair of buffers per worker. Both methods replace the hits on success
and leave them empty on error. You can reuse the buffers across indexes and
dimensions. They retain capacity until dropped.

```rust
let mut scratch = bifrost::SearchScratch::default();
let mut hits = Vec::new();
for query in queries {
    index.search_into(query, 10, &mut scratch, &mut hits)?;
    consume(&hits);
}
// Override ef for one query.
index.search_with_ef_into(other_query, 10, 64, &mut scratch, &mut hits)?;
```

Run `cargo bench --locked --bench search_scratch` to compare allocations,
reallocations, bytes and mean latency per query. It warms each API with 128
queries on 4,096 vectors, then repeats the sequence 16 times and checks for
zero steady-state allocations with the reusable buffers.

`insert` accepts any `u64` ID, including zero and `u64::MAX`. A second insert
of the same ID returns `Error::DuplicateExternalId`. A slice of the wrong
length returns `Error::DimensionMismatch`. `HnswIndex::build` fills an
empty index and assigns dense IDs `0..n-1`. A second `build`, or `build` after
an insert that already used one of those IDs, returns `DuplicateExternalId`.
Append later with `insert`.

Distance is `1 - dot(a, b)`. Insert and search vectors must be unit-normalized.
That is the fast cosine form: 0 for identical unit vectors, 2 for opposites.
`bifrost::vector::cosine_similarity` accepts arbitrary vectors. Normalize
before the index sees them. Debug builds `debug_assert` finite coordinates and
an L2 norm within `0.01` of 1 (`vector::UNIT_NORM_TOLERANCE`). Set
`Config::check_vectors` so release builds return `Error::InvalidVector` for the
same failures. The flag is not stored in `.hnsw` snapshots. Call
`LoadedHnsw::set_check_vectors` after mapping if queries should fail that way.

`Config::default()` sets `dim = 384`, `m = 16`, `ef_construction = 200`,
`ef_search = 100`, `max_level = 16`, `level_mult = 1 - 1/m` (`0.9375` when
`m = 16`), no `rng_seed`, and `check_vectors = false`.

### Upgrading from 32-bit IDs

Changing `ExternalId` from `u32` to `u64` is a Rust source break. Unsuffixed
integer literals still work. Widen typed inputs explicitly and use `u64` or
`bifrost::ExternalId` for search hits, filters, batch operations and the ID
in `Error::DuplicateExternalId`.

```rust
use bifrost::{Config, ExternalId, HnswIndex};

fn main() -> bifrost::Result<()> {
    let mut index = HnswIndex::new(Config { dim: 2, ..Config::default() })?;
    let old_id: u32 = 7;
    let new_id = (1_u64 << 32) + 7;
    index.insert(u64::from(old_id), &[1.0, 0.0])?;
    index.insert(new_id, &[0.0, 1.0])?;
    let found: ExternalId = index.search(&[0.0, 1.0], 1)?[0].id;
    assert_eq!(found, new_id);
    Ok(())
}
```

Use `u32::try_from(hit.id)` if a downstream system requires a narrower ID.
Graph accessors such as `index.node(0)` still take a dense `u32` position.
The returned `NodeMeta::external_id` holds the full caller ID.

## In-memory snapshots and atomic batches

Use `snapshot()` to keep serving one graph while you prepare another. Capturing
or cloning a snapshot takes constant time. Readers can take owned clones across
threads and keep them after the original writer drops.

```rust
use bifrost::{Config, HnswIndex};

fn main() -> bifrost::Result<()> {
    let mut index = HnswIndex::new(Config { dim: 2, ..Config::default() })?;
    index.insert(7, &[1.0, 0.0])?;
    index.insert(8, &[0.0, 1.0])?;
    let before = index.snapshot();
    let mut batch = before.begin_batch();
    batch.remove(7)?;
    batch.upsert(8, &[-1.0, 0.0])?;
    batch.insert(9, &[1.0, 0.0])?;
    let after = batch.finish()?;

    let query = [1.0, 0.0];
    let hits = after.search_filtered(&query, 1, |id| id != 9)?;
    assert_eq!((hits[0].id, hits[0].distance), (8, 2.0));
    assert_eq!(after.search(&query, 1)?[0].id, 9);
    assert_eq!(before.search(&query, 1)?[0].id, 7);
    Ok(())
}
```

Your application decides when to publish `after`. If its commit fails, drop
the candidate. The original index and `before` stay unchanged. Start the next
batch on whichever snapshot you publish.

Batch operations see earlier writes in order.

| Operation | Live ID | Missing or removed ID |
| --- | --- | --- |
| `insert(id, vector)` | Aborts with `DuplicateExternalId` | Inserts |
| `upsert(id, vector)` | Replaces the live vector | Inserts |
| `remove(id)` | Hides the vector and returns `Ok(true)` | Returns `Ok(false)` |

The last successful write determines which vector is visible. Both `insert`
and `upsert` check dimensions, finiteness and unit norm. Any error
discards all changes. Later operations and `finish()` repeat the first error.
Start a fresh batch from `before` to retry.

`after.len()` counts live IDs. `after.graph().node_count()` also counts old
nodes that can still route searches. In the example these counts are 2 and 4.
The filter hides ID 9 for one query only.

`search_filtered` returns `k` eligible live IDs, or all of them if fewer
qualify. It sorts the returned hits by distance, then ID. A selective filter
can visit the whole reachable graph. If the graph returns too few hits,
an exact scan of live IDs fills the result. Ordinary
snapshot searches also use this fallback after a removal or replacement.
See [search costs, reclamation and measurements](docs/snapshots.md#filtered-search)
for when the scan runs and how to detect it.

### Reclaim retired nodes

`after.retired_len()` counts removed and superseded nodes. Start a rebuild
with `let mut work = after.begin_compaction()`. Each `work.step(64)?` inserts
up to 64 live vectors. It returns `None` while work remains and `Some(snapshot)`
when complete. Check `work.remaining()` for progress. Drop the job to cancel
or release its source after completion.

Check that `after` is still current in the same critical section that publishes
the result. If a newer write won, discard the result and retry. See
[compaction costs and publication](docs/snapshots.md#incremental-compaction)
and the [buffered writes example](examples/buffered_writes.rs).

## Persistence

`HnswIndex::save` chooses the smallest [file layout](docs/file-format.md)
that holds every ID. Empty indexes and IDs through `u32::MAX` produce the
same v3 bytes as before. A larger ID selects v4 for the whole file, adding
four bytes per node. **Upgrade readers before saving wide IDs.** Older v3
readers reject v4 files.

`load_file` and `LoadedHnsw::open` memory-map v3 and v4 for query-only
search. Further inserts still need a live builder. A valid v2 file is
rewritten to v3 on open. Both migration and `save` use a same-directory
temporary file, `sync_all`, and `rename`. Check `loaded.header().version`
for the actual version. `bifrost::VERSION` is the newest supported version.

```rust
use bifrost::{load_file, Config, HnswIndex};

fn main() -> bifrost::Result<()> {
    let path = std::env::temp_dir().join("example.hnsw");
    let mut index = HnswIndex::new(Config {
        dim: 2,
        m: 16,
        ef_construction: 200,
        ef_search: 100,
        rng_seed: Some(1),
        ..Config::default()
    })?;
    index.insert(7, &[1.0, 0.0])?;
    index.save(&path)?;

    let loaded = load_file(&path)?;
    assert_eq!(loaded.header().node_count, 1);
    assert_eq!(loaded.node(0).unwrap().external_id, 7);
    let hits = loaded.search(&[1.0, 0.0], 1)?;
    assert_eq!(hits[0].id, 7);
    Ok(())
}
```

The mapping is read-only. Do not truncate, overwrite in place, or otherwise
mutate a mapped `.hnsw` file while a `LoadedHnsw` for that path is alive.

## The algorithm

HNSW is the graph search of Yu. A. Malkov and D. A. Yashunin,
[Efficient and robust approximate nearest neighbor search using Hierarchical
Navigable Small World graphs](https://arxiv.org/abs/1603.09320). Neighbor
selection follows that paper and [hnswlib](https://github.com/nmslib/hnswlib):
the diversity heuristic (paper Alg. 4), level multiplier `1 - 1/m`
(`Config::level_mult_for_m`), at most `M` neighbors for a new node at layer 0
and `max(M / 2, 1)` above, then outgoing caps of `2M` at layer 0 (`Mmax0`) and
`M` on upper layers (`Mmax`). Reverse-link pruning is one-sided. A dropped
outgoing edge can remain as an incoming edge on the peer.

Bifrost implements that algorithm. It does not rename it.

## Limits

Removal, replacement and filtering are available through in-memory snapshots.
Each graph can hold at most `u32::MAX` physical nodes and `u32::MAX` vector
coordinates in total. Concurrent mutation and quantization are unsupported.

## Verify

For local and Codex cloud setup, including both benchmark crates, see
[Bifrost development environment](docs/development-environment.md).
The [verification skill](.cursor/skills/verify-bifrost/SKILL.md) uses a separate
Rust tool to check the v3 fixture and record public API test results,
including v2 migration and v4 interoperability.

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

Run `bash scripts/verify-environment.sh` locally after setup to include the
verification helper, public API checks and synthetic benchmarks.

## License

MIT
