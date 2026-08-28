# HNSW graph format v0.1

This specification records the M4F–M4G implementation of RFC-0009. HNSW
graphs are catalog-owned but rebuildable derived state. Authoritative vector
bytes remain in RFC-0008 vector segments, and every graph node stores only a
generation-qualified `VectorReference`.

## Catalog version 5

Catalog version 5 appends a count of HNSW descriptors at system-header offset
52 and retains version-2 through version-4 decoding. Each descriptor occupies
128 bytes:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | HNSW index object ID |
| 8 | 8 | source vector-segment object ID |
| 16 | 8 | graph root page ID |
| 24 | 8 | exact source segment root page ID |
| 32 | 4 | vector dimensions |
| 36 | 1 | element tag |
| 37 | 1 | distance-metric tag |
| 38 | 1 | normalization tag |
| 39 | 1 | lifecycle state |
| 40 | 2 | `M` |
| 42 | 2 | reserved zero |
| 44 | 4 | `ef_construction` |
| 48 | 8 | nonzero build generation |
| 56 | 8 | applied commit sequence; zero for whole-segment builds |
| 64 | 32 | semantic vector-space identity |
| 96 | 32 | reserved zero |

Lifecycle tags are `Building=1`, `Current=2`, `Stale=3`, `Recovering=4`, and
`Failed=5`. Only `Current` can accelerate a query. Every descriptor has a
matching `OwnedObject` of kind `HnswIndex`; ownership names the exact immutable
page chain rooted by the descriptor.

## Canonical graph image

The graph is one little-endian `COHG` image with a 192-byte header. CRC32C
covers the complete image with bytes 12–15 zeroed during calculation.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `COHG` magic |
| 4 | 2 | graph version (`1`) |
| 6 | 2 | header size (`192`) |
| 8 | 4 | complete image length |
| 12 | 4 | CRC32C |
| 16 | 8 | HNSW index object ID |
| 24 | 8 | source segment object ID |
| 32 | 8 | exact source segment root |
| 40 | 4 | vector dimensions |
| 44 | 1 | element tag |
| 45 | 1 | distance-metric tag |
| 46 | 1 | normalization tag |
| 47 | 1 | reserved zero |
| 48 | 2 | `M` |
| 50 | 2 | maximum graph level |
| 52 | 4 | `ef_construction` |
| 56 | 4 | node count |
| 60 | 4 | reserved zero |
| 64 | 8 | build generation |
| 72 | 8 | applied commit sequence |
| 80 | 24 | entry-point vector reference |
| 104 | 32 | semantic vector-space identity |
| 136 | 56 | reserved zero |

The image is bounded to 256 MiB and 65,536 nodes. `M` is in `2..=128`, levels
are at most 32, and `ef_construction` is at least `M` and at most 1,048,576.
The entry point must exist at the graph's maximum level.

## Node encoding

Nodes follow the graph header in strict `VectorReference` order. A node starts
with a 32-byte header containing its 24-byte reference, total encoded length,
maximum level, and level count. An offset table of `level_count + 1` little-
endian `u32` values follows. Consecutive offsets delimit each level's packed
24-byte neighbor references.

Every neighbor list is strictly ordered and contains only nodes present at that
level. Self edges and duplicates are forbidden. Level-zero edges must be
symmetric and connect the entire graph. The base degree is bounded by `2M` and
higher levels by `M`. Readers validate lengths, offsets, targets, topology, and
the complete checksum before accepting the graph.

M4G assigns levels geometrically from a stable SplitMix64 sequence seeded by
index ID, build generation, and complete vector reference. Insertion descends
greedily from the current entry point, searches each shared layer with bounded
`ef_construction` candidate state, and selects neighbors by exact distance then
stable reference. The level-zero graph retains adjacent-reference backbone
edges so symmetric pruning cannot disconnect it. Base degree is bounded by
`2M`; upper-layer degree is bounded by `M`.

## Physical graph pages

Graph images use physical page type `HnswGraph` (`9`). Each common Coheryn page
header is followed by an 80-byte `COHP` envelope:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `COHP` magic |
| 4 | 2 | chain version (`1`) |
| 6 | 2 | first/last flags |
| 8 | 8 | HNSW index object ID |
| 16 | 8 | logical graph-image offset |
| 24 | 8 | next page ID, or zero |
| 32 | 4 | chunk length |
| 36 | 44 | reserved zero |
| 80 | variable | graph-image chunk |

Readers reject cycles, wrong page types, identity changes, discontinuous
offsets, inconsistent flags, nonzero reserved bytes, trailing payload, and
oversized chains. Publication allocates and synchronizes the complete chain
before one catalog-root switch exposes it. Rebuild retains the index object ID,
increments the build generation, and switches to a new immutable root.

## Source binding and fallback

Before use, the runtime compares descriptor, graph, and authoritative segment
identity, root, complete `VectorType`, build metadata, page ownership, and the
strictly ordered complete source-reference set. A changed segment root makes a
graph stale immediately even if its persisted state remains `Current`.

Missing, non-current, stale, corrupt, or unsupported derived state produces an
observable reason and executes authoritative exact search. Deep integrity
checking counts corrupt HNSW generations separately and does not turn
rebuildable damage into an authoritative database failure.

## Bounded traversal

Queries require nonzero `k`, `ef_search >= k`, and `ef_search <= 1,048,576`.
Traversal greedily descends every upper layer, then performs best-first
level-zero expansion while retaining at most `ef_search` nearest candidates.
All comparisons use the exact RFC-0008 metric and stable reference tie-break.
The report identifies graph build generation, configured breadth, distinct
nodes visited, and total distance evaluations.

For vector spaces split across multiple authoritative segments, each segment
graph produces at most `k` candidates and the runtime merges them by global
distance/reference order. ANN output is published only if every compatible
segment passes lifecycle, source, ownership, graph, and reference validation.
Any failure discards partial ANN work and performs one exact search over the
complete space. A governed graph removal changes only catalog ownership; vector
segments and heap references remain authoritative and immediately searchable.
