# In-memory snapshots

A snapshot pins the exact graph that a search traverses. An insert can change
an older node's outgoing edges, remove a reverse link during pruning, or
replace the entry point. Filtering out newly inserted IDs would still let
those changes affect an old search.

## Publication and storage

The [batch example](../README.md#in-memory-snapshots-and-atomic-inserts) shows
how to produce a candidate. Keep serving the base during your transaction.
After a successful commit, switch readers to the candidate in your application.
Keep using the base on failure. Two batches from the same base are independent
branches, so the application also decides how to serialize competing commits.

- Capture and clone copy fixed-size state and share two roots. The node table
  is a persistent vector indexed by dense node number. A persistent red-black
  tree maps external IDs to those numbers. Updates copy shared paths to the
  affected entries. There is no chain of earlier snapshots to walk.
- Each node stores a shared vector and a handle per occupied layer. Adding a
  new top layer needs no slots on older nodes. Editing a shared node copies
  its metadata and handles. Only a written list copies its neighbor IDs.
- A branch resumes the same ChaCha12 stream at the saved word position.
  Search scratch stays outside the snapshot. A batch marks visited nodes in
  a bitmap of at most 8 KiB. Once the graph exceeds 65,536 nodes, the batch
  switches to a hash set so scratch space grows with the nodes visited.
- A failed batch discards its private writer and returns the first insertion
  error on subsequent calls. Mutable single inserts retain their own rollback
  log. The v3 writer streams vectors in node order, so the on-disk offsets and
  mapped search interface stay the same.

## Reproduce the workload

Run the release probe with the repository toolchain.

```bash
bash scripts/cargo.sh bench --locked --bench snapshots
```

The [probe](../benches/snapshots.rs) uses the deterministic 32-dimensional
unit vectors from [issue #59](https://github.com/klgraham/bifrost/issues/59).
IDs ascend from zero. Each batch appends 128 vectors with `m=16`,
`ef_construction=200`, `ef_search=100`, `max_level=16`, `level_mult=0.5`
and `rng_seed=Some(0x5EED_5EED)`.

The following measurements come from a single-threaded macOS arm64 run with
Rust 1.87.0 and the instrumented system allocator. Timings depend on the host.

### How much old adjacency was copied?

| Base nodes | Changed nodes | Changed lists | Changed layer-0 groups | Lists copied | Copied bytes | Modeled 64-node bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 918 | 1,498 | 16/16 | 1,498 | 106,396 | 137,332 |
| 2,048 | 1,373 | 2,062 | 32/32 | 2,062 | 154,780 | 282,080 |
| 4,096 | 1,773 | 2,442 | 64/64 | 2,444 | 191,888 | 565,272 |
| 8,192 | 2,091 | 2,891 | 128/128 | 2,891 | 229,704 | 1,120,304 |

The probe compares every outgoing list on every layer of the old graph by
value. It separately compares buffer addresses with both snapshots alive.
Copied bytes count the old `u32` payload once per detached list, excluding
new links, tree paths, handles and scratch. Pruning can restore the original
contents of a written list, which happened twice at 4,096 nodes. The last
column models copying all the old link payloads in a layer's group of 64
consecutive nodes on the first write to any list in that group.

### Latency

| Base nodes | Batch with reader (ms) | Batch alone (ms) | Old top 10 (µs) | New top 10 with reader (µs) | New top 10 after drop (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 13.71 | 13.52 | 34.38 | 36.88 | 35.75 |
| 2,048 | 16.47 | 16.61 | 42.50 | 42.13 | 42.75 |
| 4,096 | 20.22 | 19.98 | 48.58 | 52.13 | 50.33 |
| 8,192 | 26.10 | 26.13 | 58.79 | 60.58 | 60.42 |

Batch times are medians of five runs from the first insert through `finish`.
The control rebuilds an identical base outside the timer and drops all other
owners before insertion. Each search column is the median of 257 queries
using generator IDs 100,000 through 100,256. A pinned reader holds a snapshot
without competing for CPU.

Sharing adds indirection to live searches. A separate side-by-side release
check at 8,192 nodes measured median top-10 latency of 39.1 µs on the original
mutable layout at `579a3ff` and 56.0 µs on this layout over 1,025 queries.
Building those indexes took 871 ms and 1,183 ms respectively. The complete
v3 files after the 128 mutable inserts matched byte for byte at all four sizes.

### Retained heap

| Base nodes | Base alone (bytes) | Both snapshots (bytes) | New alone (bytes) | Freed on reader drop (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 540,460 | 923,436 | 670,240 | 253,196 |
| 2,048 | 1,081,080 | 1,576,204 | 1,208,492 | 367,712 |
| 4,096 | 2,201,544 | 2,785,904 | 2,308,908 | 476,996 |
| 8,192 | 4,437,396 | 5,135,540 | 4,530,072 | 605,468 |

These are live requested heap bytes above the pre-build baseline. They include
paths, handles, vector storage and spare capacity. The writer and its scratch
have dropped before sampling. Allocator overhead and process RSS are excluded.

The probe asserts zero heap allocation for capture, clone and fork on these
inputs, and bounds the increase with both versions live at 8,192 nodes.
To catch temporary copies, a separate guard limits total allocation requests
from capture through two low-degree inserts and finish to 64 KiB. Starting
at 65,535 nodes, the batch crossed the bitmap limit on its second insert and
allocated 12,288 bytes in total. Starting at 65,536 nodes, it used sparse
marks from the first insert and allocated 3,024 bytes in total. The unit test
`snapshots_and_batches_reuse_old_allocations` also checks vector and ID-entry
identity and bounds how many old lists a single insert can detach.
