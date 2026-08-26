# Coheryn File Format 0.1

Status: implemented pre-V1 format. All multibyte integers are little-endian.

Decision records: [RFC-0001](../rfcs/0001-coheryn-file-format.md) and [RFC-0002](../rfcs/0002-page-format-and-buffer-contract.md).

## Physical pages

Supported sizes are 4,096, 8,192, 16,384, and 32,768 bytes. A database chooses one size at creation and cannot change it in place. Every page has a 48-byte header:

| Offset | Width | Field |
|---:|---:|---|
| 0 | 4 | `COHP` magic |
| 4 | 2 | page type |
| 6 | 2 | page-header version |
| 8 | 8 | physical page ID |
| 16 | 8 | page LSN |
| 24 | 8 | generation |
| 32 | 4 | flags |
| 36 | 4 | meaningful payload length |
| 40 | 4 | CRC32C checksum |
| 44 | 4 | reserved, zero |

The checksum covers the complete fixed-size page with bytes 40–43 treated as zero. Unused payload capacity is zero-filled by the encoder.

## Redundant superblocks

Physical pages 0 and 1 contain independent superblocks. Opening probes every supported page size, validates both physical pages, and selects the valid superblock with the greatest generation. A checkpoint writes the next generation to the alternating slot and durably synchronizes it before publishing the generation in memory.

The 96-byte superblock payload contains database magic, format major/minor, page size, UUID, feature bitmap, catalog/free-space roots, checkpoint LSN, page count, creation engine version, and checksum algorithm identifier. Reserved bytes must be written as zero and ignored by compatible readers.

## Compatibility

- Format 0.x is developmental and may change only with explicit migration tooling.
- A reader rejects an unsupported major version and any newer minor version it cannot safely interpret.
- Format major 1 becomes stable only at the Production V1 release candidate.
- A clean integrity report requires both redundant superblocks to be valid; ordinary opening can recover from either valid copy.
