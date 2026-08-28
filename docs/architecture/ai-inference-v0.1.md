# Governed inference contract v0.1

This specification records the M5B execution portion of RFC-0014. It defines a
provider-neutral process boundary and does not add a persistent format,
generated value, provenance record, or durable inference obligation.

## Adapter isolation and attachment

`coheryn-ai` has no HTTP client or model-runtime dependency. A provider adapter
implements `ModelProvider`, advertises immutable `ProviderCapabilities`, and
accepts `ProviderRequest`. Adding ONNX, llama.cpp, HTTP, Core ML, OpenVINO, or a
future adapter does not change storage, transactions, or catalog encodings.

The durable provider descriptor identifies the adapter family and contains only
a non-secret endpoint and optional opaque secret reference. The executable
adapter is attached to that `ObjectId` in a process-local registry. Attachments
do not survive reopen, cannot enter a backup or WAL, and must match the durable
provider kind.

## Exact model selection

Runtime selection uses case-insensitive model-family lookup plus the exact,
case-sensitive version. The adapter receives the immutable model `ObjectId`,
version, expected SHA-256 artifact/contract hash, provider-specific location,
and provider-neutral bytes. A response must report the identity actually
executed. A different hash fails closed and returns no output.

Capability negotiation also requires the durable provider kind and semantic
`ModelKind` to be supported. Capabilities contain finite nonzero input/output
limits and a duplicate-free model-kind set.

## Ordered governance

Every invocation applies checks in this order:

1. Validate the caller budget and adapter capabilities.
2. Match provider kind and model role.
3. Require explicit `AllowRemote` authorization for a remote adapter.
4. Check preflight cancellation and caller/provider input bounds.
5. Resolve the opaque secret reference outside durable state.
6. Recheck cancellation and subtract resolution time from provider latency.
7. Execute without holding catalog, database, transaction, or adapter-registry locks.
8. Check cancellation, total latency, exact executed hash, metered cost, and
   caller/provider output bounds before releasing a successful report.

Remote denial therefore occurs before secret resolution or adapter execution.
`LocalOnly` is the default-safe policy value; remote transmission is an
invocation-specific authorization, not an adapter configuration side effect.

## Budgets and accounting

`InferenceBudget` binds maximum end-to-end latency, provider-normalized integer
cost micro-units, input bytes, and output bytes. A zero cost limit is valid and
accepts only zero-cost responses. Latency and size limits must be nonzero.
Providers see the remaining latency after secret resolution and must
cooperatively poll `InferenceCancellationToken`. Common governance rechecks
cancellation and every post-execution limit even when an adapter returns
success.

`InferenceReport` contains model/provider object IDs, local/remote location,
output bytes, usage, elapsed time, and only a Boolean indication that a
credential was used. It never contains the credential or its reference.

## Secret boundary

`SecretResolver` converts an already validated `env://`, `keychain://`,
`vault://`, or `secret://` reference into short-lived `ResolvedSecret` bytes.
Secrets have redacted debug formatting and best-effort zeroing on drop. Provider
failure categories and secret-resolution errors are closed enums so adapters do
not propagate credential-bearing strings through runtime diagnostics.

## Current boundary

M5B performs immediate, nontransactional inference only. It does not render
prompt templates, bind output to a column, publish AI-generated state, preserve
provenance, retry work, or promise that a source change and inference obligation
commit together. Those semantics begin with RFC-0012 and RFC-0013.
