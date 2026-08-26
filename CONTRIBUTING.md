# Contributing to Coheryn

Coheryn is building a database engine whose durable contracts must survive crashes and years of upgrades. Changes to persistent formats, transaction semantics, public APIs, security ordering, or extension boundaries therefore require an RFC in `docs/rfcs/` before implementation.

## RFC process

1. Copy [`docs/rfcs/0000-template.md`](docs/rfcs/0000-template.md), allocate the next unused number, and add it to the [RFC registry](docs/rfcs/README.md).
2. Open the RFC as `Draft` with concrete invariants, compatibility impact, alternatives, and verification gates.
3. Resolve design review before changing the RFC to `Accepted`. Code that establishes the proposed durable contract starts only after acceptance.
4. Land implementation, tests, normative specifications, and RFC status `Implemented` together. Incompatible pre-V1 changes require a superseding RFC and explicit migration plan.

Small implementation corrections that do not alter an accepted contract need tests and documentation but do not require a new RFC.

## Development checks

```bash
cargo fmt --all --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
```

Every behavior change needs tests. Persistent changes additionally need corruption, compatibility, and fault-injection coverage. Keep lower-level crates independent of query, AI, and server layers.

By submitting a contribution, you agree that it will be handled under the project's contributor agreement and Apache-2.0 outbound license. External contribution intake that requires assignment will open after the contributor agreement receives legal review.
