# RFC-0015: Versioned Prompt Objects

- Status: Accepted; catalog identity foundation implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-28
- Architecture: sections 26 and 65.3
- Depends on: RFC-0028
- Supersedes: none

## Summary

Coheryn stores prompts as immutable versioned catalog objects. Each exact
version binds UTF-8 template content, its SHA-256 identity, unique ordered input
variables, and a provider-neutral expected output schema. Generated values will
reference this exact identity rather than an unversioned prompt name.

## Decision

Prompt uniqueness is `(case-folded name, exact version)`. Every exact version
has a never-reused `ObjectId`. Content is bounded to 1 MiB, schemas to 65,535
bytes, and input variables to 1,024 unique valid names. Newlines and tabs are
valid prompt content; NUL and other control bytes are rejected.

`ContentHash` is SHA-256 over the exact UTF-8 content bytes. Runtime registration
computes the hash rather than accepting it from the caller. Catalog validation
recomputes it on publication and reopen, so content/hash disagreement fails
before any partially valid snapshot is exposed.

System catalog format 7 stores prompt metadata in the shared AI-object stream.
Prompt content is catalog metadata in M5A and owns no separate pages. Larger
templates or attached assets require a future explicitly owned immutable format.
Dropping one version does not affect other versions.

## Invariants

1. Prompt identity means one exact immutable name, version, and content hash.
2. Content hash is recomputed and verified whenever the catalog is validated.
3. Input variable names are unique under deterministic unquoted-name semantics.
4. Expected output schema is nonempty, bounded, and provider-neutral.
5. Unknown tags, invalid UTF-8, malformed bounds, reserved bytes, duplicate
   versions/variables, and hash drift fail closed.

## Compatibility and verification

Format and migration rules follow RFC-0014. Codec and runtime fixtures cover
round trip, reopen, stable listing, removal, and content-hash corruption.

## Follow-up work

M5 generated-value and provenance work binds exact prompt object IDs to model,
source-data, parameters, provider execution, and output identity. Template
rendering semantics require a separate versioned contract before execution.
