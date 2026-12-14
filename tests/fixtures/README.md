# Interoperability fixtures

These [snapshot fixtures](../../docs/file-format.md) share the same three
vectors, levels, edge tables and directed neighbors. Digests cover the
decoded bytes.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `v2.hex` | 220 | `90dd4c24e481466ddf35e2af69f7d69558ab5cd7e5248100c5e3500d368ab784` |
| `v3.hex` | 220 | `70feb12b392eb223c79db095aabb0500b64ba7f1ddf1a2f6030d29aa499466ca` |
| `v4.hex` | 232 | `5271bc008b14ac56cab220d4eea7bd89ac490fcf10276e4964fd1348d3b8dba5` |

The v2 fixture is the original v3 fixture with the version set to 2 and the
CRC cleared. Migration must reproduce v3 exactly. Both use IDs 100, 200 and
300. The v4 fixture replaces the three records at byte 88 with little-endian
`u64` IDs 100, 4294967396 and 18446744073709551615, followed in each record by
the original level, padding and vector offset. The version and CRC change too.
The first two IDs have the same low 32 bits.
