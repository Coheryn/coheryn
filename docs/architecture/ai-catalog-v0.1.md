# AI catalog identity format v0.1

This specification records the M5A implementation of RFC-0014 and RFC-0015.
It introduced system catalog version 7 and no separately owned page format.
RFC-0012 extends the same stream with version-8 generated-value metadata as
specified in `ai-generated-values-v0.1.md`.

## Logical objects

The ordered `ai_objects` stream contains tagged provider, model-version, and
prompt-version descriptors. Every identity is nonzero, globally distinct from
physical owned objects, strictly increasing, and below `next_object_id`.

- Providers bind name, adapter kind, optional non-secret endpoint, and optional
  opaque external secret reference.
- Models bind name/version, semantic role, SHA-256 artifact/contract identity,
  provider ID, location, schemas, optional license, and an embedding contract.
- Prompts bind name/version, exact content, recomputed SHA-256, ordered unique
  variables, and expected output schema.

Providers own no credentials. Approved secret-reference schemes are `env://`,
`keychain://`, `vault://`, and `secret://`. URL user information and common
inline secret parameters are invalid in endpoints and model locations.

## Binary encoding

Catalog header offset 60 stores the version-7-and-later AI-object count. Each object begins
with a 128-byte zero-reserved header containing object ID, kind/subtype, bounded
lengths, references, dimensions, and fixed 32-byte identities. Variable UTF-8
fields follow in canonical field order. Prompt variables use a two-byte length
followed by bytes; validation limits each name to 255 bytes.

Provider tag is 1, model tag is 2, and prompt tag is 3. Model/provider subtype
tags are the explicit enum discriminants in `coheryn-catalog`. Unknown tags or
nonzero reserved bytes fail closed. Versions 2–6 have no AI count and decode an
empty stream. Version 6 cannot encode a nonempty stream; version 7 supports only
provider, model, and prompt tags.

## Publication

Registration and removal require a clean maintenance boundary. The runtime
clones the current immutable snapshot, allocates an identity when needed,
applies and sorts the mutation, validates every cross-reference/hash/bound, and
copy-on-write publishes the new catalog root. Failure leaves the previous root
authoritative. Provider removal fails while a model refers to it.

## Current boundary

The identity portion stores providers, models, and prompts only. Governed
inference is specified separately, and version-8 generated-value control state
consumes these exact identities without storing application payloads.
