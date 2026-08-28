# RFC-0014: Model Objects and Provider Identities

- Status: Accepted; catalog identity and governed execution implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-28
- Architecture: sections 24, 25, 61, and 65.3
- Depends on: RFC-0001, RFC-0028
- Supersedes: none

## Summary

Coheryn stores model versions and provider adapters as first-class durable
catalog objects. A model identity is independent of its physical location and
binds an immutable version label, SHA-256 artifact or remote-contract hash,
provider identity, provider-neutral schemas, role, and embedding-space metadata.
Providers store only adapter kind, a non-secret endpoint/location, and an opaque
external secret reference. Credential bytes are never catalog payloads.

## Decision

### Stable identity and versioning

Each provider and exact model version receives a never-reused nonzero
`ObjectId` from the system-catalog watermark. Provider names are unique under
the same deterministic ASCII case-insensitive lookup used by unquoted SQL
names. Model uniqueness is `(case-folded name, exact version)`; multiple model
versions may coexist for shadow migration and rollback.

`ContentHash` is exactly 32 bytes and denotes SHA-256. The all-zero digest is
reserved and rejected. Model artifact hashes are supplied by the registering
authority because local files, embedded artifacts, and remote contracts have
different acquisition boundaries. M5 execution must verify the selected
artifact/contract against this identity before inference.

### Provider boundary

The initial stable provider kinds are ONNX, llama.cpp, OpenAI-compatible HTTP,
custom HTTP, Core ML, and OpenVINO. Adding an adapter must not alter storage,
transaction, or query semantics.

Endpoints and model locations reject URL user information and common inline
credential parameters. Provider authentication is represented only by one
opaque reference using an approved scheme:

```text
env://NAME
keychain://service/account
vault://path
secret://application-key
```

Resolution happens outside catalog persistence. Backups, diagnostics, catalog
pages, WAL, and `EXPLAIN` therefore contain references, never credential values.

### Model compatibility

Every model declares a semantic role and provider-neutral input/output schema.
Embedding models additionally require nonzero bounded dimensions and a nonzero
`VectorSpaceId`; non-embedding models must not claim either field. This contract
is the future binding point between model output and RFC-0008 vector columns.
An optional license identifier records model-weight licensing independently of
the provider runtime license.

### Persistence and lifecycle

System catalog format 7 appends bounded AI-object records after version-6
full-text metadata. Versions 2 through 6 remain readable and decode with an
empty AI-object collection. AI metadata owns no database pages in M5A; embedded
artifact bytes require a later explicit owned format.

Registration and removal publish a complete validated catalog snapshot at a
clean transaction boundary. A provider cannot be removed while any model
version references it. Model versions are immutable: changing version, hash,
provider, schemas, role, location, license, or embedding contract creates a new
object rather than mutating provenance authority.

### Governed execution amendment (M5B)

Provider implementations are process-local `ModelProvider` trait objects in the
runtime-library-neutral `coheryn-ai` boundary. They negotiate adapter
kind, local/remote execution, supported model roles, and input/output limits.
The runtime attaches an implementation to a durable provider `ObjectId`; the
attachment is deliberately absent after reopen.

An invocation selects a case-insensitive model name and exact version, releases
all catalog and registry locks, resolves any credential externally, and sends
the adapter the immutable object/version/hash identity. The response reports
the artifact or remote-contract hash actually executed. Hash disagreement
fails closed before output is returned.

Remote adapters require invocation-specific `AllowRemote` authorization.
Egress denial, cancellation, and input limits run before secret resolution.
End-to-end latency includes secret resolution; providers receive the remaining
latency and a cooperative cancellation token. Cancellation, latency, metered
integer cost, and output limits are checked again after execution. Provider and
secret failures use closed safe categories rather than adapter-authored error
strings.

## Invariants

1. Stable object identities are never reused or shared with physical objects.
2. A model always references an existing provider.
3. Exact name/version pairs are unique and immutable.
4. Embedding dimensions and vector space are present together only for an
   embedding model.
5. Raw provider credentials never enter durable catalog bytes.
6. Unknown object/provider/model tags, malformed UTF-8, reserved bytes, hashes,
   bounds, references, and ordering fail closed.
7. Remote input is never transmitted without explicit per-invocation egress authorization.
8. A successful response matches the exact catalog model hash and every caller/provider bound.
9. Adapter instances and resolved credentials never enter catalog, WAL, backup, or reports.

## Compatibility

Format 7 is a pre-V1 additive catalog version. Writers publish version 7 after
the first catalog mutation; readers retain versions 2–6. Any future change to
hash algorithm, identity meaning, secret-reference semantics, or embedding
compatibility requires a superseding RFC and migration plan.

## Verification

- Version-7 codec round trips provider and embedding-model descriptors.
- Version 6 refuses to encode AI identities and remains readable when none exist.
- Runtime fixtures register, reopen, list, dependency-check, and remove objects.
- Embedded URL credentials, missing providers, zero hashes/spaces, incompatible
  embedding fields, duplicate versions, malformed lengths, and reserved bytes
  fail closed.
- Negotiation, local/remote egress, secret ordering, exact executed identity,
  cancellation, latency, cost, and size bounds have executable conformance tests.
- Runtime tests prove adapters are process-local after reopen and inference can
  execute without holding a database write boundary or blocking an active transaction.

## Follow-up work

RFC-0018 governs model shadow migration and promotion. RFC-0012/0013 govern
generated values, consistency, and durable inference obligations. M5B does not
make immediate inference transactional.
