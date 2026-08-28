# RFC-0010: Query Pipeline and Execution Interfaces

- Status: Accepted
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 21–23, 50, and 57
- Tracking issue: pending
- Supersedes: none

## Summary

Coheryn adopts a replaceable SQL syntax frontend that immediately converts
input into a source-spanned, Coheryn-owned AST. Binding resolves that AST
against one immutable system-catalog generation and produces a typed bound
tree. Logical planning, cost optimization, physical planning, and execution are
separate interfaces. The executor supports both low-overhead direct operators
and adaptive vectorized batches without exposing storage pages to SQL layers.

## Motivation

SQL is a V1 capability and will eventually address relational, search, vector,
AI, and memory operations. Letting a third-party parser AST, storage cursor, or
one execution strategy become the engine contract would make those extensions
fragile. The query pipeline needs stable ownership, diagnostics, type,
transaction, cancellation, memory, and schema-invalidation rules before parser
or executor implementation begins.

## Decision

### Pipeline ownership

The normative pipeline is:

```text
UTF-8 SQL -> lexer/parser -> Coheryn AST -> binder -> logical plan
           -> optimizer -> physical plan -> direct/batch executor
```

An external parser MAY be used later, but its syntax tree MUST be converted at
the frontend boundary. No external AST or parser error type may appear in the
public planner, optimizer, executor, prepared-statement, or extension API.

### Source and diagnostics

SQL input MUST be valid UTF-8. Every token and AST node carries a half-open byte
span `[start, end)` into the original statement. Line and column rendering is a
presentation concern derived from byte spans, so scanning remains linear and
Unicode-safe.

Diagnostics have a stable engine code, stage (`lex`, `parse`, `bind`, `plan`,
or `execute`), primary span, human-readable message, and optional labeled
secondary spans. Public callers MUST NOT need to parse display text. Malformed
input is an ordinary error and MUST NOT panic.

The lexer recognizes:

- case-insensitive ASCII keywords;
- authored unquoted and double-quoted identifiers;
- single-quoted strings with doubled-quote escapes;
- integer and decimal/exponent numeric literals;
- positional `?` and indexed `$n` parameters;
- punctuation and SQL comparison/arithmetic operators;
- `--` line comments and non-nesting `/* ... */` block comments.

The parser accepts exactly one statement per API call unless a script API is
explicitly selected. Empty statements and trailing non-comment input fail.
Resource limits bound statement bytes, tokens, nesting, list length, identifier
length, literal length, and emitted diagnostics.

### Coheryn-owned AST

The AST owns decoded identifier/literal bytes and contains no catalog or storage
references. Initial relational statement families are:

- `SELECT`, including expressions, aliases, filtering, grouping, ordering,
  limit, offset, joins, subqueries, and common table expressions;
- `INSERT`, `UPDATE`, and `DELETE`, with `RETURNING`;
- `CREATE TABLE`, `DROP TABLE`, `CREATE INDEX`, and `DROP INDEX`;
- `BEGIN`, `COMMIT`, and `ROLLBACK`;
- `EXPLAIN` and `EXPLAIN ANALYZE`.

Features may land incrementally, but unsupported syntax MUST return a precise
diagnostic rather than being accepted and ignored. Search, vector, AI, and
memory syntax will extend the owned AST through their governing RFCs.

### Binding and types

Binding reads one immutable `SystemCatalogSnapshot`. It resolves authored names
to stable object and column IDs, expands stars, establishes scopes, detects
ambiguous references, assigns parameter slots, and types every expression.
Bound nodes contain IDs and logical types rather than names as authority.

Name lookup follows RFC-0028. Aliases introduce their own scope and never alter
catalog identity. Column references MUST fail on absence or ambiguity. DML
targets MUST be checked for count, nullability, assignment compatibility, and
duplicate assignment.

RFC-0007 governs types. `NULL` begins as an unknown nullable value and is
resolved from context. Implicit coercion is conservative and deterministic:
numeric widening is allowed only when lossless under the declared type rule;
text/blob and signed/unsigned conversions require explicit casts when values
may be invalid or lossy. Boolean predicates use SQL three-valued logic.

The bound statement records catalog generation plus every referenced object's
schema version. A prepared statement MUST rebind before execution when any
referenced version changes. Unrelated catalog changes do not invalidate it.

The initial explicit-conversion syntax is `CAST(expression AS type)` using the
RFC-0007 scalar names and aliases. NULL propagates with the concrete target
type. Identity casts are valid. Signed/unsigned integer casts are checked;
integer-to-float conversion is explicit; Boolean and numeric scalars may be
rendered as text; and text may be parsed as Boolean or a finite numeric value.
Float-to-integer and blob conversions other than blob identity remain
unsupported. A known unsupported source/target pair fails during binding;
value-dependent range or parse failure is an execution-time `InvalidCast` and
must not be removed or reordered by normalization.

Built-in scalar calls resolve through one authoritative registry containing a
stable function identity, SQL name, volatility (`Immutable`, `Stable`, or
`Volatile`), and whether valid typed arguments may still error. The initial
immutable set is `ABS(number)`, `LENGTH(text_or_blob)`, `LOWER(text)`, and
`UPPER(text)`. `LENGTH` reports UTF-8 bytes for text and bytes for blobs. All
four propagate NULL; signed `ABS` uses checked arithmetic. Only immutable calls
with constant arguments may fold, and folding occurs only after successful
evaluation. Filter-merging proofs additionally require immutable, non-erroring
metadata and proven-total arguments. Unknown, mis-typed, or wrong-arity calls
fail binding rather than dispatching dynamically.

### Logical plan

Logical nodes are storage-independent and expose an ordered typed output schema.
The initial algebra includes:

- table scan, values, and empty relation;
- filter and projection;
- inner/outer/semi/anti joins;
- aggregate and distinct;
- sort, limit, and offset;
- insert, update, delete, and returning;
- catalog DDL and transaction control.

Expressions are typed trees with column IDs, parameter slots, literals,
operators, casts, scalar functions, aggregates, and subqueries. Logical plans
MUST preserve SQL NULL and duplicate-row semantics explicitly.

### Optimization and physical planning

Rule normalization precedes costing. Rules may fold constants, simplify
three-valued predicates, push safe filters/projections, decorrelate supported
subqueries, and remove redundant work. Rewrites MUST preserve error, volatility,
authorization, and NULL behavior.

The initial normalizer folds only complete immutable constant trees that
evaluate successfully. It does not fold error-producing expressions or trees
containing parameters/columns, and constant-filter elimination retains bound
schema dependencies even when physical table access disappears. Empty-result
replacement is limited to safe scan and literal-values inputs so it cannot hide
an error produced by an earlier operator.

Adjacent filters MAY combine only when every expression form in both predicates
is closed, immutable, and proven non-erroring. The initial guard excludes
parameters, arithmetic, ordered floating-point comparisons that can fail on
NaN, and every unclassified future expression form. This preserves the fact
that an outer predicate originally runs only for rows accepted by its inner
predicate. Projection removal is limited to an exact stable table ID, column
ID, ordinal, type, and arity identity over another projection. General filter
pushdown and projection fusion remain deferred until volatility and error
metadata make their legality explicit.

Costing considers estimated rows, selectivity, CPU, memory, page reads, index
traversal, sorting, and joins. Table and column statistics are process-local
and keyed by exact stable table identity plus schema version. A provider result
MUST match that key and pass row-width, duplicate-column, NULL-count, and
distinct-count validation before use. Missing or incomplete evidence remains
explicitly unknown; the optimizer MUST NOT invent selectivity from absent
distribution evidence.

Comparable costs use saturating integer units so repeated planning and ties are
deterministic across supported platforms. Physical plans retain the estimated
cardinality and both direct/batch alternatives for inspection. Memory remains a
separate governed byte estimate rather than being silently mixed into work
units. Later RFCs add vector, text, AI, and memory cost dimensions without
changing the optimizer interface.

Physical nodes select heap/index access, join/aggregate/sort algorithms, and
direct versus batch execution. Indexes are acceleration only: a stale, invalid,
or incompatible derived index MUST fall back to authoritative storage.

The initial `ORDER BY` slice resolves every key to a projected expression or
alias and stores a stable projected ordinal. This restriction keeps sorting
after projection and `DISTINCT`; hidden sort columns remain deferred until the
plan carries an explicit hidden-output contract. Multiple keys compare
lexicographically. Defaults are `ASC NULLS LAST` and `DESC NULLS FIRST`, and
explicit `NULLS FIRST`/`LAST` overrides direction. Equal keys retain
authoritative input order. Floating keys use deterministic IEEE total ordering,
including NaN and signed zero.

The initial physical sort is stable and in-memory. Scan sorts select batch
execution, account full retained row bytes, expose conservative `n log2(n)`
comparison work, and check cancellation during ingestion and comparison. No
implicit disk spill occurs: exceeding the query budget fails closed with a
resource-limit error until an external-sort run format and cleanup protocol are
specified.

The initial aggregation slice supports scalar and grouped `COUNT`, `SUM`,
`MIN`, and `MAX`, post-aggregation `HAVING`, and ordinary typed expression
composition around aggregate results. Grouped columns may participate in
larger deterministic expressions; every non-aggregate column reference in the
projection or `HAVING` MUST be covered by a `GROUP BY` expression. Constants
and parameters need not be grouped. Nested aggregates, aggregate `DISTINCT`,
window functions, and grouping sets remain unsupported. Aggregates are
forbidden in `WHERE` and `GROUP BY`, and `HAVING` must bind as Boolean.

Logical lowering deduplicates identical group/aggregate leaves used by
projection and `HAVING`, materializes those leaves in one aggregate operator,
evaluates `HAVING` over its typed intermediate row, and only then evaluates the
authored projection. `DISTINCT`, ordering, limit, and offset remain downstream
of that final projection. Aggregate expressions therefore never enter the
ordinary per-row evaluator, and an aggregate referenced only by `HAVING` does
not become a visible result column.

`COUNT(*)` counts input rows, while `COUNT(expression)` ignores NULL. `SUM`,
`MIN`, and `MAX` ignore NULL and return NULL when no non-NULL input exists;
scalar aggregation over empty input emits one row, including zero for both
forms of `COUNT`, while grouped aggregation over empty input emits no rows.
`SUM` retains its argument's numeric type and uses checked arithmetic.

Grouping treats NULL values as one group and all floating NaN values as one
group; signed floating zero follows equality semantics. `MIN` and `MAX` use the
same deterministic IEEE total ordering as sorting for floating values. The
initial physical aggregate retains in-memory group state, charges state and
variable-width values to the execution budget, checks cancellation during
input consumption, and does not spill. Scan aggregation therefore selects
batch execution. Scalar output cardinality is exactly one; absent distribution
statistics, grouped cardinality conservatively remains the input cardinality.

The initial join slice supports chained `JOIN`/`INNER JOIN`, `LEFT [OUTER]
JOIN`, `RIGHT [OUTER] JOIN`, `FULL [OUTER] JOIN`, `LEFT SEMI JOIN`, and `LEFT
ANTI JOIN` clauses with a mandatory `ON` predicate. Table aliases may use `AS`
or the conventional implicit form. Binding creates a left-to-right scope,
rejects duplicate qualifiers and ambiguous unqualified columns, records every
table's independent schema dependency, and assigns ordinary join columns
concatenated row ordinals. `*` expands visible tables in that order. Each `ON`
expression may refer to the accumulated left scope and its new right table,
must be Boolean, and may not contain aggregates. A semi/anti right input is
visible only to its `ON` predicate and is absent from the resulting scope.

Outer joins MUST mark every null-extended side nullable in the bound output
contract, including previously accumulated left inputs of right/full joins.
Only predicate TRUE constitutes a match; FALSE and NULL do not match. Left,
right, and full joins emit one NULL-extended row for an unmatched preserved-side
row. Left semi joins emit each matching left row exactly once, regardless of
right multiplicity. Left anti joins emit only left rows for which no TRUE match
exists.

Physical planning supports deterministic nested-loop and right-build hash
joins. Hash eligibility is deliberately narrow: the complete `ON` predicate
must be one equality between a column from the accumulated left row and a
column from the current right row, with identical concrete logical types.
Reversed operand order is equivalent. Validated statistics must provide both
input cardinalities, and the linear build/probe work plus a fixed setup charge
must be strictly lower than Cartesian pair work. Unknown estimates, small
inputs, non-equality predicates, same-side equalities, compound predicates, and
expression keys MUST retain nested-loop execution.

Direct execution materializes both inputs. Governed batch execution streams the
left input and materializes the right input under the query memory budget. A
hash join indexes non-NULL right keys in authoritative row order and probes
left rows without iterating hash-table order. SQL NULL and floating NaN keys are
not indexed; positive and negative floating zero share one canonical key. The
bound equality predicate is re-evaluated before a candidate is accepted.

Both algorithms emit matched pairs in left order and right order within each
left row. An unmatched left row is emitted at its left-row position; unmatched
right rows are appended in right order after the left input is exhausted. Semi
and anti output retains left order. The batch working set accounts retained
right rows, the right-match bitmap, hash keys, and bucket row indexes; it checks
cancellation during materialization and matching and fails closed without spill
when the budget is exhausted.

Until selectivity or key-distribution evidence exists, costing uses the
Cartesian row-pair count as predicate work. Inner output uses that pair bound;
left/right/full output conservatively adds the preserved input bound(s), while
semi/anti output is bounded by the left input. Costs add input widths/page reads
and treat the operator as blocking, so scan joins select batch execution. Cross,
`USING`, `NATURAL`, lateral, right semi/anti, and merge joins remain deferred
and unsupported rather than being accepted with altered semantics.

### Governed hybrid retrieval

RFC-0022 extends the owned AST, binder, logical algebra, and physical tree with
canonical `SEARCH HYBRID` syntax. The initial SQL form is deliberately bounded:
it operates on one unjoined table, requires a positive literal `LIMIT`, accepts
an explicit dimension-checked F32 vector literal, and validates candidate depth,
HNSW effort, weights, and RRF constant during binding. Model-derived embeddings
remain outside SQL until their lifecycle and provenance are governed by M5.

The logical hybrid operator sits above an optional structured filter and below
projection. It does not authorize rows. A caller must use the runtime's
authorized preparation boundary to place an `AuthorizedCandidateSet<RowId>`
directly above the unique matching table scan. Structured predicates may narrow
that certified scope, but no optimizer or executor may widen it or infer
authorization. Semantic execution without the scope fails closed.

The physical weighted-RRF operator is blocking and therefore selects governed
batch execution. Its cost includes both bounded producer windows, and
deterministic `EXPLAIN` exposes stable source identities, limits, weights, RRF
constant, method, and the authorization requirement. Direct and batch paths
delegate to the same governed runtime retrieval contract and must return
identical ordered rows at one snapshot.

Filter-aware planning may select semantic-first only for a predicate-free,
scan-adjacent certified scope and only from validated schema-scoped statistics.
Every structured predicate is an absolute reordering barrier: it executes
before semantic statistics, scoring, traversal, and fusion. Unknown evidence
selects structured-first. The selected strategy and its authorization,
candidate-count, policy-generation, table-cardinality, and predicate evidence
are part of the authoritative physical plan and deterministic `EXPLAIN` output.

### Single-column index joins

The first index-join slice probes a live RFC-0029 index on a bare right-hand
table for a typed column-equality predicate. It supports inner, left outer,
left semi, and left anti joins. Right and full outer joins retain hash or
nested-loop execution because producing unmatched right rows requires an
authoritative right-side enumeration. Filtered, projected, aggregated, or
otherwise derived right inputs are ineligible.

Planner evidence identifies the exact index, table, schema version, and column;
the runtime supplies this evidence only for a catalog descriptor whose B+Tree
handle is currently open. Known row counts are required for cost selection.
The deterministic comparison considers nested-loop pair work, hash build/probe
work, and per-left-row B+Tree probe work. Unknown statistics or missing live
evidence fall back to existing algorithms.

Execution reads the left input in authoritative order, performs one explicit-
snapshot lookup per equality-matchable key, retains stable row-ID duplicate
order from the index, and re-evaluates the complete join predicate over every
candidate. NULL and NaN keys produce no candidates. Batch execution budgets
the candidates retained for one probe and checks cancellation between probes
and candidates. A missing runtime handle or heap/index disagreement fails
closed; execution never substitutes a heap scan behind an already selected
physical index join.

Unknown or incomplete-cost authoritative heap scans conservatively select batch
execution. A validated small scan may select direct execution only when its
integer total is no greater than the batch alternative; ties therefore prefer
direct execution. Constant-only and modifying/catalog/transaction-control plans
select direct execution. The physical plan carries the referenced schema
dependencies and is revalidated before execution.

### Execution

Execution receives an explicit transaction/snapshot, bound parameters, resource
budget, and cancellation handle. Operators never start or commit a transaction
implicitly except through an explicitly documented autocommit facade.

Direct execution is preferred for point reads, indexed lookup, and small DML.
Batch execution uses owned column vectors plus a validity bitmap for scans,
joins, sorting, aggregation, bulk work, and future search/AI operators. Batch
size adapts to row width and remaining query memory; it is not a global constant.

The direct and batch executors consume the selected physical operator tree as
their sole algorithm authority. Logical-plan execution is a compatibility entry
point that physicalizes before running; it is not a second executor
implementation. Runtime physical execution revalidates the physical plan's
schema dependencies. Batch stream nodes own their bounded expression metadata,
allowing compatibility physicalization without borrowing a temporary plan. A
physical plan retains no duplicate logical-semantics tree.

All operators use a pull-based result contract with bounded batches. Blocking
operators account for memory and spill only through a future governed temporary
storage interface. Exceeding a limit fails deterministically and releases pins,
scratch memory, and temporary state.

A failed modifying statement makes its explicit transaction non-committable.
Until statement savepoints provide local rollback, callers MUST abort that
transaction; execution MUST retain write ownership until abort completes.

`EXPLAIN` is side-effect free. `EXPLAIN ANALYZE` executes normally and clearly
reports that side effects occur for modifying statements.

M3J fixes the initial result contract as ordered non-null `section` and
`detail` text rows. The renderer exposes the selected execution mode,
cardinality and cost alternatives, normalization report, stable schema
dependencies, and authoritative physical operator tree. `EXPLAIN ANALYZE`
adds returned-row, affected-row, and elapsed-nanosecond measurements after
executing that tree. Its DML remains governed by the caller-owned transaction;
plain `EXPLAIN` never invokes the wrapped operator. Nested explanations and
wrapped transaction control are rejected. The normative output and failure
rules are specified by
[`explain-diagnostics-v0.1.md`](../architecture/explain-diagnostics-v0.1.md).

## Invariants

1. Parser implementation details never escape the Coheryn AST boundary.
2. Every user-visible syntax/binding error has an original-source byte span.
3. Bound column/table authority is a stable catalog ID, never a mutable name.
4. A plan executes only against compatible referenced schema versions.
5. Rewrites preserve NULL, duplicate, volatility, authorization, and error semantics.
6. Query operators access rows through transactional table/index interfaces,
   never raw page mutation.
7. Cancellation, errors, and limits release all pins and query-owned resources.
8. Direct and batch paths produce identical ordered results when order is defined.

## Compatibility and migration

AST, bound-tree, and plan encodings are internal pre-V1 APIs and are not stored
in database files. Prepared plans are process-local and are rebound after
restart. SQL text stored later in views, defaults, generated columns, policies,
or jobs requires a separately versioned canonical expression encoding before it
becomes persistent.

Adding a reserved keyword is compatibility-sensitive. New keywords SHOULD be
contextual where possible. Public diagnostic codes become stable at V1; display
wording may improve without a compatibility promise.

## Security and failure analysis

The frontend enforces byte, token, nesting, and collection limits before large
allocations. Numeric scanning and span arithmetic use checked operations.
Comments and quoted values terminate only according to explicit grammar rules.

Authorization hooks execute after name binding but before protected values are
read or optimizer rewrites could expose them. Error messages must not disclose
unauthorized object existence. Functions and extensions declare volatility,
side effects, and execution permissions; the optimizer may not duplicate or
reorder unsafe calls.

Query memory, runtime, output rows, recursion, and future AI/provider work are
budgeted. Cancellation is checked at operator boundaries and within long loops.
SQL parsing and ordinary embedded execution remain synchronous.

## Alternatives considered

- Exposing an external parser AST was rejected because it couples every later
  stage and public API to dependency-specific syntax choices.
- Combining binding and parsing was rejected because catalog state would make
  syntax tests nondeterministic and prevent useful prepared ASTs.
- A row-only executor was rejected because scans, analytics, vector search, and
  AI batching need amortized operation and allocation costs.
- A batch-only executor was rejected because point operations and short DML pay
  unnecessary materialization overhead.
- Silently accepting unsupported clauses was rejected because it can return
  plausible but incorrect results.

## Verification

- Unit tests cover every token, grammar production, scope rule, coercion, plan
  node, and physical operator.
- Lexer/parser fuzzing asserts termination, bounded allocation, valid spans, and
  no panic for arbitrary bytes converted to UTF-8 inputs.
- Golden diagnostics verify codes, stages, primary spans, and recovery points.
- Parser round-trip/property tests cover authored identifiers and literals.
- Binder tests use immutable catalog fixtures for missing, ambiguous, stale,
  nullable, and coercion cases.
- Direct and batch executors share conformance fixtures.
- Differential SQL suites compare overlapping semantics with SQLite and/or
  PostgreSQL, including NULLs, overflow, ordering, grouping, and DML effects.
- Cancellation, memory limits, active schema changes, transaction conflicts,
  and error cleanup receive deterministic tests.

## Follow-up work

M3B implements the lexer, parser, AST, diagnostics, binder, and initial logical
plan. M3C implements direct/batch execution and SQL DDL/DML integration. M3D
implements normalization, physical operators, conservative schema-scoped
statistics, deterministic initial costing, and guarded filter/projection rules;
both execution families now consume physical nodes natively, completing M3D.
M3E now includes governed sorting, scalar/grouped aggregation with `HAVING` and
composed aggregate expressions, deterministic
nested-loop inner/outer/left-semi/left-anti joins, cost-selected single-key hash
joins, the initial checked cast and scalar-function registry, and the RFC-0029
transactional single-column secondary-index lifecycle. Runtime-evidenced,
cost-selected single-column index joins now cover inner, left outer, left semi,
and left anti semantics across both executor families. RFC-0030 adds stable-ID
`CREATE [UNIQUE] INDEX` and `DROP INDEX` plans with conditional DDL semantics.
M3I adds typed `CHECKPOINT`, `VACUUM`, `ANALYZE`, `REINDEX <index>`, and
`INTEGRITY CHECK` statements. They traverse the owned AST, binder, logical and
physical plan, and direct execution context; batch mode uses the governed
direct-command fallback. Administration is autocommit-only, and `REINDEX`
binds and revalidates stable index identity. Database-level `BACKUP` and
`RESTORE` remain runtime/CLI operations because they publish filesystem
artifacts outside one open SQL session. Remaining relational syntax follows.
M3J adds owned `EXPLAIN` and `EXPLAIN ANALYZE` wrappers through parsing,
binding, logical and physical planning, deterministic rendering, and direct
execution. Schema dependencies and selected physical methods remain
authoritative, plain explanation is side-effect free, and analyzed DML retains
normal transaction-failure semantics.
RFC-0011 and later search/AI RFCs extend expressions, plans, costs, and physical
operators without replacing this pipeline.
