# EXPLAIN diagnostics v0.1

This specification defines the M3J relational-plan observability boundary under
RFC-0010. It exposes the physical plan already selected for execution; it does
not reconstruct a second display-only plan.

## Syntax and result contract

```sql
EXPLAIN <statement>;
EXPLAIN ANALYZE <statement>;
```

Both forms return two non-null `TEXT` columns named `section` and `detail`.
Rows are emitted in this order:

1. selected executor mode and estimated root cardinality;
2. direct and batch cost alternatives;
3. normalization counters;
4. stable object/schema dependencies in binding order;
5. the physical operator tree in deterministic pre-order;
6. for `ANALYZE` only, one `actual` row.

Plan rows name selected physical methods, including heap access, distinct,
sort, aggregation, and join algorithms. Unknown estimates and costs are written
as `unknown`; they are never silently represented as zero.

The plan and metadata rows are stable for the same physical plan. The final
measurement has the form:

```text
rows=<returned rows> rows_affected=<modified rows> elapsed_ns=<duration>
```

Elapsed time is intentionally observational and therefore non-deterministic.
Consumers should select rows by `section` and parse named fields rather than
depending on wall-clock values.

## Execution semantics

Plain `EXPLAIN` performs binding, normalization, costing, and physical
selection, but never invokes the wrapped operator. It is side-effect free even
when the wrapped statement is DDL, DML, or administration.

`EXPLAIN ANALYZE` executes the authoritative wrapped physical operator tree.
For modifying statements, effects belong to the caller's normal transaction,
and failures make that transaction non-committable under RFC-0010. The outer
diagnostic result always reports zero affected rows; the wrapped count is
reported in the `actual` row. Cancellation and execution failures are returned
normally and do not produce a misleading partial report.

Nested `EXPLAIN` is rejected by the grammar. `BEGIN`, `COMMIT`, and `ROLLBACK`
cannot be wrapped because transaction ownership belongs to the execution API,
not an operator inside a diagnostic statement.

## Invariants

1. Displayed operator and algorithm choices come from the authoritative
   physical plan.
2. Schema dependencies remain attached to the outer prepared plan and are
   revalidated immediately before execution.
3. Plain `EXPLAIN` never calls a storage mutation or administration method.
4. `EXPLAIN ANALYZE` does not weaken DML serialization, failure, commit, or
   abort rules.
5. Unknown estimates remain explicit, and timing is never treated as a stable
   compatibility value.

Per-operator counters, memory and spill telemetry, and `EXPLAIN AI` extend this
row protocol in later observability milestones without replacing the owned
AST, logical plan, or physical-plan interfaces.
