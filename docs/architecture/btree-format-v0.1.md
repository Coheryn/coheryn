# B+Tree+ and Row Directory Format v0.1

Status: implemented ordered-index and durable-row-directory kernel.

Decision record: [RFC-0004](../rfcs/0004-btree-plus.md).

## Structure

Every tree has a stable `BTreeInternal` root page owned by its catalog object. The root always has at least one child; an empty tree therefore consists of the root and one empty `BTreeLeaf`. Descendant levels are balanced, and leaf pages form a checked bidirectional chain.

Internal separators contain the first key of their right child. Search uses the leftmost child whose separator is not less than the target, ensuring duplicate keys that span leaves are not skipped. Forward scans follow `next`; reverse scans follow `previous` and validate the backlink at every step.

## Node payload

Nodes occupy the complete physical-page payload capacity. Fixed-capacity payloads make a structural root change representable as one physiological WAL delta with byte-identical redo and undo lengths.

The 48-byte node header is little-endian:

| Offset | Size | Meaning |
|---:|---:|---|
| 0 | 4 | `COBI` magic |
| 4 | 2 | format version (`1`) |
| 6 | 1 | leaf (`1`) or internal (`2`) |
| 7 | 1 | reserved zero |
| 8 | 4 | leaf entry or separator count |
| 12 | 4 | shared-prefix length |
| 16 | 4 | used payload length |
| 20 | 4 | reserved zero |
| 24 | 8 | previous leaf, otherwise zero |
| 32 | 8 | next leaf, otherwise zero |
| 40 | 8 | leftmost internal child, otherwise zero |

Unused payload bytes must be zero. Readers reject unknown versions/kinds, invalid lengths, nonzero reserved bytes or padding, missing children, wrong page types, unordered entries, inconsistent separators, cycles, unbalanced leaves, and broken sibling links.

## Keys and entries

Keys use unsigned lexicographic byte ordering. Each node stores the longest shared prefix when all encoded keys are inline; entries store only their suffix. Keys over 512 bytes use an immutable validated overflow chain and retain their total length in the node reference. Covering values remain inline and must fit one leaf entry.

Leaf versions contain:

```text
key
covering value or row reference
created_tx
deleted_tx
```

Entries sort by key, value, creator transaction, then deleter transaction. This provides deterministic duplicate-key ordering. Visibility is resolved by the transaction manager, so uncommitted structural changes do not expose uncommitted entries.

## Crash-safe structural publication

Mutation uses a copy-on-write packing protocol:

1. Acquire transaction-lifetime write ownership of the stable root page.
2. Read the current linked leaves and apply the logical version change.
3. Greedily repack new leaves and internal levels, producing splits, merges, root growth, or root contraction as required.
4. Write and synchronize every new, still-unreachable descendant page.
5. Append one full-payload root delta to the transaction WAL chain.
6. Install the new root payload with that record's page LSN.
7. Commit flushes the WAL, publishes visibility, and releases root ownership before the page may reach storage.

Per-page first-writer ownership prevents a later winner from chaining a physical image behind an unfinished loser, so undo cannot overwrite a committed successor. Different index roots remain independently writable. If a crash occurs before root publication, new pages are unreachable. If a committed root was not flushed, redo installs it. Loser undo restores the old root through a compensation record. The stable physical root ID never changes.

MVCC compaction asks the transaction manager for the oldest safe reclamation horizon, removes aborted creations and sufficiently old committed deletions, and repacks the reachable tree. Reclamation of now-unreachable copy-on-write pages is delegated to the physical free-space vacuum.

For ownership-aware vacuum, the tree exposes a deeply validated, sorted mark set containing its stable root, every reachable internal/leaf node, and every referenced overflow-key page. The scanner validates overflow chains and fails closed on cycles or wrong page types before any page can be proposed for reclamation.

## Durable row directory

`RowDirectory` is a unique B+Tree+ mapping from the big-endian `RowId` key to a 10-byte `(PageId, SlotId)` location. Insert, relocation, and removal acquire first-updater-wins ownership for the logical row. Relocation creates a new visible location version while retaining the row identity; older snapshots continue resolving the former version.

The transactional heap connects CRUD directly to this directory. M2E persists the resulting ownership graph and adds physical reclamation for unreachable copy-on-write nodes.
