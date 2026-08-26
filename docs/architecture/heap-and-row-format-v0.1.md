# Heap and Row Format 0.1

Status: implemented pre-V1 format. All multibyte values are little-endian.

Decision record: [RFC-0003](../rfcs/0003-heap-storage-and-row-encoding.md).

## Heap payload

A physical `Heap` page contains a fixed-capacity heap payload. Tuple bodies grow backward from the end while the slot directory grows forward after a 32-byte header.

| Header offset | Width | Field |
|---:|---:|---|
| 0 | 4 | `COHH` magic |
| 4 | 2 | heap format version |
| 6 | 2 | header size |
| 8 | 2 | total slot count |
| 10 | 2 | live slot count |
| 12 | 2 | first free byte after slot directory |
| 14 | 2 | first byte of packed tuple area |
| 16 | 8 | page-local mutation generation |
| 24 | 4 | flags |
| 28 | 4 | reserved |

Each 16-byte slot records tuple offset, tuple length, live/deleted state, and a 64-bit logical `RowId`. Deleted entries remain in place and are reused. Compaction repacks live tuple bodies without renumbering slots or changing row IDs.

Validation rejects unknown slot states, invalid boundaries, zero live row IDs, tuple ranges outside the data area, overlapping tuples, and counter mismatches. Multiple slots may carry the same logical row ID because each is a distinct MVCC version; the durable row directory selects the snapshot-visible location.

## Row tuple

Rows begin with a 48-byte `COHT` header containing format version, column count, schema version, tuple flags, creating/deleting transaction IDs, commit sequence, null-bitmap length, and total tuple length.

The header is followed by:

1. one bit per column indicating SQL null;
2. `column_count + 1` 32-bit offsets into the value-data region;
3. typed value bytes.

Non-null values begin with a stable one-byte type tag. Version 1 supports Boolean, signed/unsigned 64-bit integers, Float64, UTF-8 text, inline bytes, and an overflow reference containing first page and total length. Decoding checks the entire offset table before accessing any cell.

## Overflow chains

Large values use physical `Overflow` pages. Each payload contains `COHO` magic, version, first/last flags, next-page ID, total logical length on the first page, and chunk length. Reconstruction verifies every link, page identity sequence, unique page IDs, flags, chunk bounds, and final total length.

## Logical heap integration

`HeapFile` performs typed CRUD through the buffer pool. It tracks per-page free space for page selection and currently rebuilds row locations from the catalog-supplied heap page list, rejecting duplicate identities. The implemented B+Tree+ `RowDirectory` now provides the durable, MVCC-aware mapping without changing row IDs or tuple encodings; direct transactional `HeapFile` integration is the next storage slice.

Cross-page row movement is deliberately deferred until WAL can make the source deletion and destination insertion atomic.
