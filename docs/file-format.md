# Bifrost `.hnsw` files

`HnswIndex::save` selects one ID width for the entire index. The version
field determines the node stride. Readers should never infer it from file size.

| Version | When written | On open |
| --- | --- | --- |
| 2 | Legacy files without a checksum | Validate, atomically replace with v3, then reopen |
| 3 | Empty index or every ID fits in `u32` | Map directly and zero-extend IDs to `u64` |
| 4 | At least one ID exceeds `u32::MAX` | Map directly and read `u64` IDs |

Upgrade every reader before introducing a wide ID. Older v3 readers reject
v4. The Rust constant `VERSION` gives the newest supported version (4).
`LoadedHnsw::header().version` reports the mapped version (3 or 4).
Both saves and v2 migration write and sync a sibling temporary file before
renaming it over the destination. Existing mappings keep the original file.
Never edit or truncate a mapped file in place.

## Header

All numbers use little-endian encoding. The header occupies 64 bytes.
Offsets below are byte positions from the start of the file.

| Offset | Type | Field |
| ---: | --- | --- |
| 0 | `u32` | Magic `0x484E5357` (bytes `57 53 4e 48`) |
| 4 | `u16` | Version |
| 6 | `u16` | Dimension D |
| 8 | `u32` | Node count N |
| 12 | `u8` | Neighbor parameter M |
| 14, 16 | `u16` each | Construction and search widths |
| 18 | `u8` | Maximum level |
| 24 | `f64` | Level multiplier |
| 32 | `u32` | Entry node index |
| 36, 37 | `u8` each | Entry level and layer count L |
| 38 | `u32` | CRC-32 of all bytes from offset 64 to EOF (zero in v2) |

Writers zero all unused header bytes. Readers reject unknown versions.

## Data sections

The following sections are consecutive, with no alignment gaps.

| Section | Bytes | Contents |
| --- | ---: | --- |
| Vectors | 4 × N × D | Packed `f32` coordinates |
| Nodes | N × stride | One record per dense node index |
| Edge offsets | 4 × N × L | Start of each list in neighbor entries |
| Edge lengths | 4 × N × L | Number of neighbors per list |
| Edges | 4 × E | E directed neighbors as `u32` node indexes |

Node field offsets use half-open byte ranges relative to each record.

| Version | Stride | External ID | Level | Zero padding | Vector offset |
| --- | ---: | --- | --- | --- | --- |
| v2, v3 | 12 | `0..4` | `4` | `5..8` | `8..12` |
| v4 | 16 | `0..8` | `8` | `9..12` | `12..16` |

IDs must be unique at their encoded width. Each vector offset is a `u32`
count of coordinates. The vectors must cover the coordinate section exactly
once. Both N and N × D must fit in `u32`. The largest possible node index
is `u32::MAX - 1`, even for a record whose external ID is `u64::MAX`.

Both edge tables use slot `level * N + node`. Lists are packed in slot
order, including empty slots above a node's level. Neighbors in each list
are sorted, unique and in range. The final span must end exactly at EOF.
Validation precedes v2 migration, so malformed files remain unchanged.

## Measured sizes

The [interoperability fixtures](../tests/fixtures/README.md) have three
2D vectors, three layers and six directed edges. The two edge tables and
the neighbor data are byte-identical across versions.

| Measurement | v3 | v4 |
| --- | ---: | ---: |
| File including header | 220 B | 232 B |
| Data per node excluding header | 52 B | 56 B |
| Node record | 12 B | 16 B |
| One neighbor | 4 B | 4 B |

On 64-bit macOS with Rust 1.87, `size_of::<NodeMeta>()` grew from 12 to
16 bytes, `SearchHit` grew from 8 to 16 bytes and `NodeIndex` stayed at
4 bytes. The in-memory metadata holds a `u64` for either file version. The
codec encodes each field explicitly, independent of Rust struct layout.
