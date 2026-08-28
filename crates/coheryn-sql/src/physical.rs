use crate::{
    normalize, AdministrationCommand, BinaryOperator, BoundAssignment, BoundColumnDefinition,
    BoundExpression, BoundExpressionKind, BoundOrderKey, BoundTargetColumn, CardinalityEstimate,
    JoinKind, Literal, LogicalOperator, LogicalOutput, LogicalPlan, NoStatistics,
    NormalizationReport, SchemaDependency, StatisticsError, StatisticsProvider, TableStatistics,
    TransactionAction,
};
use coheryn_candidate::AuthorizedCandidateSet;
use coheryn_catalog::{ObjectId, SystemCatalogSnapshot};
use coheryn_types::RowId;
use std::error::Error;
use std::fmt;

const PAGE_BYTES: u64 = 8 * 1024;
const DIRECT_STARTUP_UNITS: u64 = 4;
const BATCH_STARTUP_UNITS: u64 = 32;
const DIRECT_CPU_UNITS_PER_ROW: u64 = 4;
const BATCH_CPU_UNITS_PER_ROW: u64 = 1;
const HASH_JOIN_SETUP_ROWS: u64 = 16;
const INDEX_PROBE_UNITS: u64 = 4;
const PAGE_READ_UNITS: u64 = 16;
const BATCH_MEMORY_ROWS: u64 = 1_024;

/// Executor family selected for a physical plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutionMode {
    /// Low-overhead row-at-a-time execution.
    Direct,
    /// Pull-based adaptive column batches.
    Batch,
}

/// Authoritative physical access method for a table scan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TableAccessMethod {
    /// Snapshot-visible heap tuples in stable logical row-ID order.
    HeapScan,
}

/// Governed algorithm for applying an authorization-certified candidate set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateFilterMethod {
    /// Canonical binary-search membership without auxiliary allocation.
    BinarySearch,
}

/// Auditable evidence carried by a physical candidate filter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateCostEvidence {
    /// Number of authorized identities available to the operator.
    pub candidate_count: u64,
    /// Security-policy generation certifying those identities.
    pub policy_generation: u64,
}

/// Governed hybrid rank-combination algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HybridSearchMethod {
    /// RFC-0022 normalized weighted reciprocal-rank fusion.
    WeightedReciprocalRank,
}

/// Candidate-generation order selected for governed hybrid retrieval.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HybridCandidateStrategy {
    /// Materialize and narrow the certified relational input before retrieval.
    StructuredFirst,
    /// Retrieve directly from a scan-adjacent certified scope without a predicate.
    SemanticFirst,
}

/// Auditable proof and cost inputs for hybrid candidate-generation selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HybridPlanningEvidence {
    /// Certified scope evidence, absent for an unexecutable ordinary plan.
    pub authorization: Option<CandidateCostEvidence>,
    /// Schema-scoped analyzed source cardinality, when available.
    pub table_rows: CardinalityEstimate,
    /// Whether a structured predicate must narrow the scope before retrieval.
    pub structured_filter: bool,
}

/// Physical duplicate-elimination algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DistinctMethod {
    /// Budget-accounted in-memory unique-row retention.
    InMemory,
}

/// Governed physical sorting algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SortMethod {
    /// Stable in-memory comparison sort; budget exhaustion fails closed.
    InMemory,
}

/// Governed physical aggregation algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregateMethod {
    /// Deterministic in-memory grouped state; budget exhaustion fails closed.
    InMemory,
}

/// Governed physical join algorithm.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JoinMethod {
    /// Deterministic nested-loop join with a budgeted materialized right side.
    NestedLoop,
    /// Deterministic right-build hash join over one equality key per input.
    Hash {
        /// Key ordinal in the accumulated left row.
        left_ordinal: u32,
        /// Key ordinal local to the right row.
        right_ordinal: u32,
    },
    /// Per-left-row point probes into a live right-table secondary index.
    Index {
        /// Key ordinal in the accumulated left row.
        left_ordinal: u32,
        /// Key ordinal local to the right row.
        right_ordinal: u32,
        /// Stable executable index identity.
        index_id: ObjectId,
        /// Owning bare right-table identity.
        right_table_id: ObjectId,
    },
}

/// Deterministic resource estimate for one executor family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanCost {
    /// Fixed setup work.
    pub startup_units: u64,
    /// Per-row computation work.
    pub cpu_units: u64,
    /// Estimated heap pages read.
    pub page_reads: u64,
    /// Estimated peak working memory in bytes.
    pub memory_bytes: u64,
    /// Comparable integer work units, excluding the governed memory budget.
    pub total_units: u64,
}

/// Cost known from validated statistics or explicitly unavailable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CostEstimate {
    /// The plan lacks enough trustworthy statistics for a comparison.
    Unknown,
    /// Deterministic cost computed from validated statistics.
    Known(PlanCost),
}

/// Auditable direct and batch alternatives considered by physical planning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CostComparison {
    /// Row-at-a-time alternative.
    pub direct: CostEstimate,
    /// Column-batch alternative.
    pub batch: CostEstimate,
}

/// Failure to consume statistics safely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlanningError {
    /// A statistics provider violated its schema-scoped contract.
    Statistics(StatisticsError),
}

impl fmt::Display for PlanningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Statistics(error) => write!(formatter, "invalid planner statistics: {error}"),
        }
    }
}

impl Error for PlanningError {}

impl From<StatisticsError> for PlanningError {
    fn from(error: StatisticsError) -> Self {
        Self::Statistics(error)
    }
}

/// Process-local typed physical plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalPlan {
    /// Catalog generation observed during binding.
    pub catalog_generation: u64,
    /// Referenced schema versions required at execution.
    pub dependencies: Vec<SchemaDependency>,
    /// Selected executor family.
    pub execution_mode: ExecutionMode,
    /// Estimated root cardinality after conservative relational bounds.
    pub estimated_rows: CardinalityEstimate,
    /// Alternatives used for deterministic executor selection.
    pub costs: CostComparison,
    /// Physical operator tree.
    pub root: PhysicalOperator,
    /// Ordered typed result schema.
    pub output: Vec<LogicalOutput>,
    /// Deterministic rewrites applied before physical selection.
    pub normalization: NormalizationReport,
}

impl PhysicalPlan {
    /// Returns whether referenced objects retain their required schema versions.
    pub fn is_compatible_with(&self, catalog: &SystemCatalogSnapshot) -> bool {
        self.dependencies.iter().all(|dependency| {
            catalog.tables.iter().any(|table| {
                table.object_id == dependency.object_id
                    && table.schema_version == dependency.schema_version
            })
        })
    }
}

/// One deterministic row in a rendered physical-plan explanation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExplainRow {
    /// Diagnostic family such as `summary`, `cost`, `dependency`, or `plan`.
    pub section: String,
    /// Stable human-readable detail within the section.
    pub detail: String,
}

/// Renders authoritative physical metadata and the selected operator tree.
pub fn render_physical_plan(plan: &PhysicalPlan) -> Vec<ExplainRow> {
    let mut rows = vec![ExplainRow {
        section: "summary".into(),
        detail: format!(
            "execution_mode={} estimated_rows={}",
            execution_mode_name(plan.execution_mode),
            cardinality_name(plan.estimated_rows)
        ),
    }];
    rows.push(ExplainRow {
        section: "cost".into(),
        detail: format!("direct {}", cost_name(plan.costs.direct)),
    });
    rows.push(ExplainRow {
        section: "cost".into(),
        detail: format!("batch {}", cost_name(plan.costs.batch)),
    });
    rows.push(ExplainRow {
        section: "normalization".into(),
        detail: format!(
            "expressions_folded={} filters_removed={} empty_relations={} filters_merged={} projections_removed={}",
            plan.normalization.expressions_folded,
            plan.normalization.filters_removed,
            plan.normalization.empty_relations,
            plan.normalization.filters_merged,
            plan.normalization.projections_removed
        ),
    });
    for dependency in &plan.dependencies {
        rows.push(ExplainRow {
            section: "dependency".into(),
            detail: format!(
                "object_id={} schema_version={}",
                dependency.object_id.get(),
                dependency.schema_version
            ),
        });
    }
    render_operator(&plan.root, 0, &mut rows);
    rows
}

fn render_operator(operator: &PhysicalOperator, depth: usize, rows: &mut Vec<ExplainRow>) {
    let indentation = "  ".repeat(depth);
    let detail = match operator {
        PhysicalOperator::TableScan { table_id, access } => {
            format!("TableScan table_id={} access={access:?}", table_id.get())
        }
        PhysicalOperator::Values { rows } => format!("Values rows={}", rows.len()),
        PhysicalOperator::Filter { .. } => "Filter".into(),
        PhysicalOperator::CandidateFilter {
            method, evidence, ..
        } => format!(
            "CandidateFilter method={method:?} candidates={} policy_generation={}",
            evidence.candidate_count, evidence.policy_generation
        ),
        PhysicalOperator::HybridSearch {
            request,
            method,
            strategy,
            evidence,
            ..
        } => render_hybrid_operator(request, *method, *strategy, *evidence),
        PhysicalOperator::Join { kind, method, .. } => {
            format!("Join kind={kind:?} method={method:?}")
        }
        PhysicalOperator::Project { expressions, .. } => {
            format!("Project expressions={}", expressions.len())
        }
        PhysicalOperator::Distinct { method, .. } => format!("Distinct method={method:?}"),
        PhysicalOperator::Aggregate {
            group_by,
            projection,
            method,
            ..
        } => format!(
            "Aggregate method={method:?} groups={} expressions={}",
            group_by.len(),
            projection.len()
        ),
        PhysicalOperator::Sort { keys, method, .. } => {
            format!("Sort method={method:?} keys={}", keys.len())
        }
        PhysicalOperator::Limit { limit, offset, .. } => format!(
            "Limit limit={} offset={}",
            limit.is_some(),
            offset.is_some()
        ),
        PhysicalOperator::Insert { table_id, .. } => {
            format!("Insert table_id={}", table_id.get())
        }
        PhysicalOperator::Update { table_id, .. } => {
            format!("Update table_id={}", table_id.get())
        }
        PhysicalOperator::Delete { table_id, .. } => {
            format!("Delete table_id={}", table_id.get())
        }
        PhysicalOperator::CreateTable { name, .. } => format!("CreateTable name={name}"),
        PhysicalOperator::CreateIndex { name, .. } => format!("CreateIndex name={name}"),
        PhysicalOperator::DropTable { name, .. } => format!("DropTable name={name}"),
        PhysicalOperator::DropIndex { name, .. } => format!("DropIndex name={name}"),
        PhysicalOperator::TransactionControl(action) => {
            format!("TransactionControl action={action:?}")
        }
        PhysicalOperator::Administration(command) => format!("Administration {command:?}"),
        PhysicalOperator::Explain { analyze, .. } => format!("Explain analyze={analyze}"),
    };
    rows.push(ExplainRow {
        section: "plan".into(),
        detail: format!("{indentation}{detail}"),
    });
    match operator {
        PhysicalOperator::Filter { input, .. }
        | PhysicalOperator::CandidateFilter { input, .. }
        | PhysicalOperator::HybridSearch { input, .. }
        | PhysicalOperator::Project { input, .. }
        | PhysicalOperator::Distinct { input, .. }
        | PhysicalOperator::Aggregate { input, .. }
        | PhysicalOperator::Sort { input, .. }
        | PhysicalOperator::Limit { input, .. }
        | PhysicalOperator::Insert { input, .. }
        | PhysicalOperator::Update { input, .. }
        | PhysicalOperator::Delete { input, .. } => render_operator(input, depth + 1, rows),
        PhysicalOperator::Join { left, right, .. } => {
            render_operator(left, depth + 1, rows);
            render_operator(right, depth + 1, rows);
        }
        PhysicalOperator::Explain { plan, .. } => render_operator(&plan.root, depth + 1, rows),
        PhysicalOperator::TableScan { .. }
        | PhysicalOperator::Values { .. }
        | PhysicalOperator::CreateTable { .. }
        | PhysicalOperator::CreateIndex { .. }
        | PhysicalOperator::DropTable { .. }
        | PhysicalOperator::DropIndex { .. }
        | PhysicalOperator::TransactionControl(_)
        | PhysicalOperator::Administration(_) => {}
    }
}

fn render_hybrid_operator(
    request: &crate::BoundHybridSearch,
    method: HybridSearchMethod,
    strategy: HybridCandidateStrategy,
    evidence: HybridPlanningEvidence,
) -> String {
    let authorization = evidence.authorization.map_or_else(
        || ("required", "unknown".into(), "unknown".into()),
        |value| {
            (
                "certified",
                value.candidate_count.to_string(),
                value.policy_generation.to_string(),
            )
        },
    );
    format!(
        "HybridSearch method={method:?} strategy={strategy:?} table_id={} text_column_id={} vector_column_id={} k={} candidate_depth={} ef_search={} text_weight={} vector_weight={} rank_constant={} authorization={} candidates={} policy_generation={} table_rows={} structured_filter={}",
        request.table_id.get(),
        request.text_column_id.get(),
        request.vector_column_id.get(),
        request.k,
        request.candidate_depth,
        request.ef_search,
        request.text_weight,
        request.vector_weight,
        request.rank_constant,
        authorization.0,
        authorization.1,
        authorization.2,
        cardinality_name(evidence.table_rows),
        evidence.structured_filter,
    )
}

const fn execution_mode_name(mode: ExecutionMode) -> &'static str {
    match mode {
        ExecutionMode::Direct => "direct",
        ExecutionMode::Batch => "batch",
    }
}

fn cardinality_name(cardinality: CardinalityEstimate) -> String {
    match cardinality {
        CardinalityEstimate::Unknown => "unknown".into(),
        CardinalityEstimate::Known(rows) => rows.to_string(),
    }
}

fn cost_name(cost: CostEstimate) -> String {
    match cost {
        CostEstimate::Unknown => "unknown".into(),
        CostEstimate::Known(cost) => format!(
            "startup={} cpu={} page_reads={} memory={} total={}",
            cost.startup_units,
            cost.cpu_units,
            cost.page_reads,
            cost.memory_bytes,
            cost.total_units
        ),
    }
}

/// Typed physical operator family for the initial relational slice.
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicalOperator {
    /// Authoritative table access.
    TableScan {
        /// Stable table identity.
        table_id: ObjectId,
        /// Selected access method.
        access: TableAccessMethod,
    },
    /// Constant expression tuples.
    Values {
        /// Rows evaluated in authored order.
        rows: Vec<Vec<BoundExpression>>,
    },
    /// Three-valued predicate evaluation.
    Filter {
        /// Input operator.
        input: Box<Self>,
        /// Bound Boolean predicate.
        predicate: BoundExpression,
    },
    /// Authorization-certified row-identity restriction.
    CandidateFilter {
        /// Identity-preserving input operator.
        input: Box<Self>,
        /// Canonical authorized identities and producer evidence.
        candidates: AuthorizedCandidateSet<RowId>,
        /// Selected bounded membership algorithm.
        method: CandidateFilterMethod,
        /// Cost and policy evidence exposed through `EXPLAIN`.
        evidence: CandidateCostEvidence,
    },
    /// Authorization-gated native semantic producers plus weighted rank fusion.
    HybridSearch {
        /// Filtered identity-preserving input containing a certified scope.
        input: Box<Self>,
        /// Stable bound source/query configuration.
        request: crate::BoundHybridSearch,
        /// Selected fusion algorithm.
        method: HybridSearchMethod,
        /// Selected safe candidate-generation order.
        strategy: HybridCandidateStrategy,
        /// Authorization, predicate, and statistics evidence for the choice.
        evidence: HybridPlanningEvidence,
    },
    /// Predicate inner join.
    Join {
        /// Requested relational semantics.
        kind: JoinKind,
        /// Streaming or materialized left input.
        left: Box<Self>,
        /// Budget-accounted materialized right input.
        right: Box<Self>,
        /// Boolean predicate over concatenated values.
        predicate: BoundExpression,
        /// Left input width.
        left_width: u32,
        /// Right input width.
        right_width: u32,
        /// Selected physical algorithm.
        method: JoinMethod,
    },
    /// Ordered scalar projection.
    Project {
        /// Input operator.
        input: Box<Self>,
        /// Bound output expressions.
        expressions: Vec<(BoundExpression, Option<String>)>,
    },
    /// Duplicate elimination.
    Distinct {
        /// Input operator.
        input: Box<Self>,
        /// Selected governed algorithm.
        method: DistinctMethod,
    },
    /// Scalar or grouped aggregation.
    Aggregate {
        /// Input operator.
        input: Box<Self>,
        /// Grouping expressions.
        group_by: Vec<BoundExpression>,
        /// Group/aggregate output expressions.
        projection: Vec<(BoundExpression, Option<String>)>,
        /// Selected governed algorithm.
        method: AggregateMethod,
    },
    /// Stable lexicographic result ordering.
    Sort {
        /// Input operator.
        input: Box<Self>,
        /// Projected-row ordering keys.
        keys: Vec<BoundOrderKey>,
        /// Selected governed algorithm.
        method: SortMethod,
    },
    /// Output offset and bound.
    Limit {
        /// Input operator.
        input: Box<Self>,
        /// Optional row limit.
        limit: Option<BoundExpression>,
        /// Optional skipped rows.
        offset: Option<BoundExpression>,
    },
    /// Transactional insertion.
    Insert {
        /// Stable target table.
        table_id: ObjectId,
        /// Target columns in input order.
        columns: Vec<BoundTargetColumn>,
        /// Values-producing input.
        input: Box<Self>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Transactional update.
    Update {
        /// Stable target table.
        table_id: ObjectId,
        /// Identity-preserving target input.
        input: Box<Self>,
        /// Simultaneous assignments.
        assignments: Vec<BoundAssignment>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Transactional deletion.
    Delete {
        /// Stable target table.
        table_id: ObjectId,
        /// Identity-preserving target input.
        input: Box<Self>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Catalog table creation.
    CreateTable {
        /// Suppress an existing-table failure.
        if_not_exists: bool,
        /// Whether binding observed the table already.
        already_exists: bool,
        /// Authored table name.
        name: String,
        /// Validated columns.
        columns: Vec<BoundColumnDefinition>,
    },
    /// Catalog secondary-index creation.
    CreateIndex {
        /// Suppress an existing-index failure.
        if_not_exists: bool,
        /// Whether binding observed the index already.
        already_exists: bool,
        /// Enforce non-NULL uniqueness.
        unique: bool,
        /// Authored index name.
        name: String,
        /// Stable owning table identity.
        table_id: ObjectId,
        /// Authored table name.
        table_name: String,
        /// Stable key-column identity.
        column_id: coheryn_catalog::ColumnId,
        /// Authored column name.
        column_name: String,
    },
    /// Catalog table removal.
    DropTable {
        /// Suppress a missing-table failure.
        if_exists: bool,
        /// Resolved table identity.
        table_id: Option<ObjectId>,
        /// Authored table name.
        name: String,
    },
    /// Catalog secondary-index removal.
    DropIndex {
        /// Suppress a missing-index failure.
        if_exists: bool,
        /// Resolved index identity.
        index_id: Option<ObjectId>,
        /// Authored index name.
        name: String,
    },
    /// Explicit transaction control.
    TransactionControl(TransactionAction),
    /// Governed database administration.
    Administration(AdministrationCommand),
    /// Render one authoritative physical plan and optionally execute it.
    Explain {
        /// Whether execution measurements are requested.
        analyze: bool,
        /// Wrapped authoritative physical plan.
        plan: Box<PhysicalPlan>,
    },
}

/// Selects a typed physical plan using conservative pre-statistics defaults.
///
/// Unknown-cardinality table scans use adaptive batches. Constant-only plans,
/// DDL, DML, and transaction control use the direct executor.
pub fn physicalize(plan: &LogicalPlan) -> PhysicalPlan {
    match physicalize_with_statistics(plan, &NoStatistics) {
        Ok(plan) => plan,
        Err(error) => unreachable!("no-statistics provider failed: {error}"),
    }
}

/// Selects a physical plan using exact-schema, provider-owned statistics.
///
/// # Errors
///
/// Returns [`PlanningError`] when supplied statistics are malformed or belong
/// to a different table/schema identity than the requested dependency.
pub fn physicalize_with_statistics(
    plan: &LogicalPlan,
    statistics: &impl StatisticsProvider,
) -> Result<PhysicalPlan, PlanningError> {
    if let LogicalOperator::Explain {
        analyze,
        plan: explained,
    } = &plan.root
    {
        return Ok(PhysicalPlan {
            catalog_generation: plan.catalog_generation,
            dependencies: plan.dependencies.clone(),
            execution_mode: ExecutionMode::Direct,
            estimated_rows: CardinalityEstimate::Unknown,
            costs: CostComparison {
                direct: CostEstimate::Known(PlanCost {
                    startup_units: 0,
                    cpu_units: 0,
                    page_reads: 0,
                    memory_bytes: 0,
                    total_units: 0,
                }),
                batch: CostEstimate::Unknown,
            },
            root: PhysicalOperator::Explain {
                analyze: *analyze,
                plan: Box::new(physicalize_with_statistics(explained, statistics)?),
            },
            output: plan.output.clone(),
            normalization: NormalizationReport::default(),
        });
    }
    let normalized = normalize(plan);
    let logical = normalized.plan;
    let estimate = estimate_operator(&logical.root, &logical.dependencies, statistics)?;
    let costs = compare_costs(estimate);
    let execution_mode = select_mode(&logical.root, costs);
    Ok(PhysicalPlan {
        catalog_generation: logical.catalog_generation,
        dependencies: logical.dependencies.clone(),
        execution_mode,
        estimated_rows: estimate.output_rows,
        costs,
        root: lower_operator(&logical.root, &logical.dependencies, statistics)?,
        output: logical.output.clone(),
        normalization: normalized.report,
    })
}

fn select_mode(operator: &LogicalOperator, costs: CostComparison) -> ExecutionMode {
    if is_modifying(operator) || !contains_scan(operator) {
        ExecutionMode::Direct
    } else if contains_blocking_operator(operator) {
        ExecutionMode::Batch
    } else if let (CostEstimate::Known(direct), CostEstimate::Known(batch)) =
        (costs.direct, costs.batch)
    {
        if direct.total_units <= batch.total_units {
            ExecutionMode::Direct
        } else {
            ExecutionMode::Batch
        }
    } else {
        // Adaptive batching is the governed fallback for an unknown scan.
        ExecutionMode::Batch
    }
}

#[derive(Clone, Copy)]
struct OperatorEstimate {
    output_rows: CardinalityEstimate,
    work_rows: CardinalityEstimate,
    average_row_bytes: Option<u64>,
    page_reads: Option<u64>,
    blocking: bool,
}

#[allow(clippy::too_many_lines)] // Central exhaustive costing prevents unaccounted operators.
fn estimate_operator(
    operator: &LogicalOperator,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<OperatorEstimate, PlanningError> {
    match operator {
        LogicalOperator::TableScan { table_id } => {
            let Some(dependency) = dependencies
                .iter()
                .find(|dependency| dependency.object_id == *table_id)
            else {
                return Ok(OperatorEstimate::unknown());
            };
            let Some(statistics) = provider.table_statistics(*table_id, dependency.schema_version)
            else {
                return Ok(OperatorEstimate::unknown());
            };
            validate_statistics(&statistics, *table_id, dependency.schema_version)?;
            Ok(OperatorEstimate::table(&statistics))
        }
        LogicalOperator::Values { rows } => Ok(OperatorEstimate {
            output_rows: CardinalityEstimate::Known(rows.len() as u64),
            work_rows: CardinalityEstimate::Known(rows.len() as u64),
            average_row_bytes: Some(8),
            page_reads: Some(0),
            blocking: false,
        }),
        LogicalOperator::Filter { input, .. } => {
            // Without predicate distribution evidence, every input row may pass.
            estimate_operator(input, dependencies, provider)
        }
        LogicalOperator::CandidateFilter { input, candidates } => {
            estimate_candidate_filter(input, candidates.len() as u64, dependencies, provider)
        }
        LogicalOperator::HybridSearch { input, request } => {
            estimate_hybrid(input, request, dependencies, provider)
        }
        LogicalOperator::Join {
            kind, left, right, ..
        } => estimate_join(*kind, left, right, dependencies, provider),
        LogicalOperator::Project { input, .. }
        | LogicalOperator::Insert { input, .. }
        | LogicalOperator::Update { input, .. }
        | LogicalOperator::Delete { input, .. } => estimate_operator(input, dependencies, provider),
        LogicalOperator::Distinct { input } => {
            let mut estimate = estimate_operator(input, dependencies, provider)?;
            // Without value distribution evidence, every row may be distinct.
            estimate.work_rows = add_rows(estimate.work_rows, estimate.output_rows);
            estimate.blocking = true;
            Ok(estimate)
        }
        LogicalOperator::Aggregate {
            input, group_by, ..
        } => {
            let mut estimate = estimate_operator(input, dependencies, provider)?;
            let input_rows = estimate.output_rows;
            estimate.work_rows = add_rows(estimate.work_rows, input_rows);
            estimate.output_rows = if group_by.is_empty() {
                CardinalityEstimate::Known(1)
            } else {
                input_rows
            };
            estimate.blocking = true;
            Ok(estimate)
        }
        LogicalOperator::Sort { input, .. } => {
            let mut estimate = estimate_operator(input, dependencies, provider)?;
            estimate.blocking = true;
            if let Some(rows) = estimate.output_rows.known() {
                estimate.work_rows = add_rows(
                    estimate.work_rows,
                    CardinalityEstimate::Known(rows.saturating_mul(log2_ceil(rows))),
                );
            }
            Ok(estimate)
        }
        LogicalOperator::Limit {
            input,
            limit,
            offset,
        } => {
            let mut estimate = estimate_operator(input, dependencies, provider)?;
            if let CardinalityEstimate::Known(rows) = estimate.output_rows {
                let offset = offset.as_ref().and_then(nonnegative_integer).unwrap_or(0);
                let after_offset = rows.saturating_sub(offset);
                estimate.output_rows = CardinalityEstimate::Known(
                    limit
                        .as_ref()
                        .and_then(nonnegative_integer)
                        .map_or(after_offset, |limit| after_offset.min(limit)),
                );
            }
            Ok(estimate)
        }
        LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_) => Ok(OperatorEstimate {
            output_rows: CardinalityEstimate::Known(0),
            work_rows: CardinalityEstimate::Known(0),
            average_row_bytes: Some(0),
            page_reads: Some(0),
            blocking: false,
        }),
        LogicalOperator::Explain { .. } => unreachable!("EXPLAIN is physicalized at plan root"),
    }
}

fn estimate_hybrid(
    input: &LogicalOperator,
    request: &crate::BoundHybridSearch,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<OperatorEstimate, PlanningError> {
    let mut estimate = estimate_operator(input, dependencies, provider)?;
    let producer_work = u64::try_from(request.candidate_depth)
        .unwrap_or(u64::MAX)
        .saturating_mul(2);
    estimate.work_rows = add_rows(
        estimate.work_rows,
        CardinalityEstimate::Known(producer_work),
    );
    estimate.output_rows = CardinalityEstimate::Known(u64::try_from(request.k).unwrap_or(u64::MAX));
    estimate.blocking = true;
    Ok(estimate)
}

fn estimate_candidate_filter(
    input: &LogicalOperator,
    candidate_count: u64,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<OperatorEstimate, PlanningError> {
    let mut estimate = estimate_operator(input, dependencies, provider)?;
    let probes = match estimate.output_rows {
        CardinalityEstimate::Known(rows) => {
            CardinalityEstimate::Known(rows.saturating_mul(log2_ceil(candidate_count).max(1)))
        }
        CardinalityEstimate::Unknown => CardinalityEstimate::Unknown,
    };
    estimate.work_rows = add_rows(estimate.work_rows, probes);
    estimate.output_rows = match estimate.output_rows {
        CardinalityEstimate::Known(rows) => CardinalityEstimate::Known(rows.min(candidate_count)),
        CardinalityEstimate::Unknown => CardinalityEstimate::Known(candidate_count),
    };
    Ok(estimate)
}

fn estimate_join(
    kind: JoinKind,
    left: &LogicalOperator,
    right: &LogicalOperator,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<OperatorEstimate, PlanningError> {
    let left = estimate_operator(left, dependencies, provider)?;
    let right = estimate_operator(right, dependencies, provider)?;
    let pairs = multiply_rows(left.output_rows, right.output_rows);
    let output_rows = match kind {
        JoinKind::Inner => pairs,
        JoinKind::LeftOuter => add_rows(pairs, left.output_rows),
        JoinKind::RightOuter => add_rows(pairs, right.output_rows),
        JoinKind::FullOuter => add_rows(add_rows(pairs, left.output_rows), right.output_rows),
        JoinKind::LeftSemi | JoinKind::LeftAnti => left.output_rows,
    };
    Ok(OperatorEstimate {
        output_rows,
        work_rows: add_rows(add_rows(left.work_rows, right.work_rows), pairs),
        average_row_bytes: if matches!(kind, JoinKind::LeftSemi | JoinKind::LeftAnti) {
            left.average_row_bytes
        } else {
            left.average_row_bytes
                .zip(right.average_row_bytes)
                .map(|(left, right)| left.saturating_add(right))
        },
        page_reads: left
            .page_reads
            .zip(right.page_reads)
            .map(|(left, right)| left.saturating_add(right)),
        blocking: true,
    })
}

impl OperatorEstimate {
    const fn unknown() -> Self {
        Self {
            output_rows: CardinalityEstimate::Unknown,
            work_rows: CardinalityEstimate::Unknown,
            average_row_bytes: None,
            page_reads: None,
            blocking: false,
        }
    }

    fn table(statistics: &TableStatistics) -> Self {
        let page_reads = statistics.row_count.known().and_then(|rows| {
            statistics
                .average_row_bytes
                .map(|width| rows.saturating_mul(width).saturating_add(PAGE_BYTES - 1) / PAGE_BYTES)
        });
        Self {
            output_rows: statistics.row_count,
            work_rows: statistics.row_count,
            average_row_bytes: statistics.average_row_bytes,
            page_reads,
            blocking: false,
        }
    }
}

fn validate_statistics(
    statistics: &TableStatistics,
    table_id: ObjectId,
    schema_version: u32,
) -> Result<(), StatisticsError> {
    if statistics.table_id != table_id || statistics.schema_version != schema_version {
        return Err(StatisticsError::WrongStatisticsIdentity);
    }
    statistics.validate()
}

fn compare_costs(estimate: OperatorEstimate) -> CostComparison {
    let (Some(work_rows), Some(output_rows), Some(width), Some(page_reads)) = (
        estimate.work_rows.known(),
        estimate.output_rows.known(),
        estimate.average_row_bytes,
        estimate.page_reads,
    ) else {
        return CostComparison {
            direct: CostEstimate::Unknown,
            batch: CostEstimate::Unknown,
        };
    };
    let memory_rows = if estimate.blocking {
        output_rows
    } else {
        output_rows.min(BATCH_MEMORY_ROWS)
    };
    CostComparison {
        direct: CostEstimate::Known(plan_cost(
            DIRECT_STARTUP_UNITS,
            DIRECT_CPU_UNITS_PER_ROW,
            work_rows,
            page_reads,
            width.saturating_mul(memory_rows),
        )),
        batch: CostEstimate::Known(plan_cost(
            BATCH_STARTUP_UNITS,
            BATCH_CPU_UNITS_PER_ROW,
            work_rows,
            page_reads,
            width.saturating_mul(memory_rows),
        )),
    }
}

fn plan_cost(
    startup_units: u64,
    cpu_units_per_row: u64,
    rows: u64,
    page_reads: u64,
    memory_bytes: u64,
) -> PlanCost {
    let cpu_units = rows.saturating_mul(cpu_units_per_row);
    let io_units = page_reads.saturating_mul(PAGE_READ_UNITS);
    PlanCost {
        startup_units,
        cpu_units,
        page_reads,
        memory_bytes,
        total_units: startup_units
            .saturating_add(cpu_units)
            .saturating_add(io_units),
    }
}

fn add_rows(left: CardinalityEstimate, right: CardinalityEstimate) -> CardinalityEstimate {
    match (left, right) {
        (CardinalityEstimate::Known(left), CardinalityEstimate::Known(right)) => {
            CardinalityEstimate::Known(left.saturating_add(right))
        }
        _ => CardinalityEstimate::Unknown,
    }
}

fn multiply_rows(left: CardinalityEstimate, right: CardinalityEstimate) -> CardinalityEstimate {
    match (left, right) {
        (CardinalityEstimate::Known(left), CardinalityEstimate::Known(right)) => {
            CardinalityEstimate::Known(left.saturating_mul(right))
        }
        _ => CardinalityEstimate::Unknown,
    }
}

fn log2_ceil(value: u64) -> u64 {
    if value <= 1 {
        0
    } else {
        u64::from(u64::BITS - (value - 1).leading_zeros())
    }
}

fn nonnegative_integer(expression: &BoundExpression) -> Option<u64> {
    let BoundExpressionKind::Literal(Literal::Number(value)) = &expression.kind else {
        return None;
    };
    value.parse().ok()
}

fn is_modifying(operator: &LogicalOperator) -> bool {
    matches!(
        operator,
        LogicalOperator::Insert { .. }
            | LogicalOperator::Update { .. }
            | LogicalOperator::Delete { .. }
            | LogicalOperator::CreateTable { .. }
            | LogicalOperator::CreateIndex { .. }
            | LogicalOperator::DropTable { .. }
            | LogicalOperator::DropIndex { .. }
            | LogicalOperator::TransactionControl(_)
            | LogicalOperator::Administration(_)
            | LogicalOperator::Explain { .. }
    )
}

fn contains_scan(operator: &LogicalOperator) -> bool {
    match operator {
        LogicalOperator::TableScan { .. } => true,
        LogicalOperator::Filter { input, .. }
        | LogicalOperator::CandidateFilter { input, .. }
        | LogicalOperator::HybridSearch { input, .. }
        | LogicalOperator::Project { input, .. }
        | LogicalOperator::Distinct { input }
        | LogicalOperator::Aggregate { input, .. }
        | LogicalOperator::Sort { input, .. }
        | LogicalOperator::Limit { input, .. }
        | LogicalOperator::Insert { input, .. }
        | LogicalOperator::Update { input, .. }
        | LogicalOperator::Delete { input, .. } => contains_scan(input),
        LogicalOperator::Join { left, right, .. } => contains_scan(left) || contains_scan(right),
        LogicalOperator::Values { .. }
        | LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_)
        | LogicalOperator::Explain { .. } => false,
    }
}

fn contains_blocking_operator(operator: &LogicalOperator) -> bool {
    match operator {
        LogicalOperator::Distinct { .. }
        | LogicalOperator::Aggregate { .. }
        | LogicalOperator::Join { .. }
        | LogicalOperator::Sort { .. }
        | LogicalOperator::HybridSearch { .. } => true,
        LogicalOperator::Filter { input, .. }
        | LogicalOperator::CandidateFilter { input, .. }
        | LogicalOperator::Project { input, .. }
        | LogicalOperator::Limit { input, .. }
        | LogicalOperator::Insert { input, .. }
        | LogicalOperator::Update { input, .. }
        | LogicalOperator::Delete { input, .. } => contains_blocking_operator(input),
        LogicalOperator::TableScan { .. }
        | LogicalOperator::Values { .. }
        | LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_)
        | LogicalOperator::Explain { .. } => false,
    }
}

fn select_hybrid_strategy(
    input: &LogicalOperator,
    request: &crate::BoundHybridSearch,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<(HybridCandidateStrategy, HybridPlanningEvidence), PlanningError> {
    let structured_filter = matches!(input, LogicalOperator::Filter { .. });
    let authorization = logical_authorization_evidence(input);
    let table_rows = hybrid_table_rows(request.table_id, dependencies, provider)?;
    let safe_semantic_scope = matches!(
        input,
        LogicalOperator::CandidateFilter { input, .. }
            if matches!(input.as_ref(), LogicalOperator::TableScan { table_id } if *table_id == request.table_id)
    );
    let semantic_cost_is_known_lower = authorization.is_some_and(|scope| {
        table_rows
            .known()
            .is_some_and(|rows| scope.candidate_count <= rows)
    });
    let strategy = if !structured_filter && safe_semantic_scope && semantic_cost_is_known_lower {
        HybridCandidateStrategy::SemanticFirst
    } else {
        HybridCandidateStrategy::StructuredFirst
    };
    Ok((
        strategy,
        HybridPlanningEvidence {
            authorization,
            table_rows,
            structured_filter,
        },
    ))
}

fn logical_authorization_evidence(input: &LogicalOperator) -> Option<CandidateCostEvidence> {
    match input {
        LogicalOperator::CandidateFilter { candidates, .. } => Some(CandidateCostEvidence {
            candidate_count: u64::try_from(candidates.len()).unwrap_or(u64::MAX),
            policy_generation: candidates.policy_generation(),
        }),
        LogicalOperator::Filter { input, .. } => logical_authorization_evidence(input),
        _ => None,
    }
}

fn hybrid_table_rows(
    table_id: ObjectId,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<CardinalityEstimate, PlanningError> {
    let Some(dependency) = dependencies
        .iter()
        .find(|dependency| dependency.object_id == table_id)
    else {
        return Ok(CardinalityEstimate::Unknown);
    };
    let Some(statistics) = provider.table_statistics(table_id, dependency.schema_version) else {
        return Ok(CardinalityEstimate::Unknown);
    };
    validate_statistics(&statistics, table_id, dependency.schema_version)?;
    Ok(statistics.row_count)
}

fn lower_operator(
    operator: &LogicalOperator,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<PhysicalOperator, PlanningError> {
    Ok(match operator {
        LogicalOperator::TableScan { table_id } => lower_table_scan(*table_id),
        LogicalOperator::Values { rows } => PhysicalOperator::Values { rows: rows.clone() },
        LogicalOperator::Filter { input, predicate } => PhysicalOperator::Filter {
            input: Box::new(lower_operator(input, dependencies, provider)?),
            predicate: predicate.clone(),
        },
        LogicalOperator::CandidateFilter { input, candidates } => {
            PhysicalOperator::CandidateFilter {
                input: Box::new(lower_operator(input, dependencies, provider)?),
                candidates: candidates.clone(),
                method: CandidateFilterMethod::BinarySearch,
                evidence: CandidateCostEvidence {
                    candidate_count: candidates.len() as u64,
                    policy_generation: candidates.policy_generation(),
                },
            }
        }
        LogicalOperator::HybridSearch { input, request } => {
            let (strategy, evidence) =
                select_hybrid_strategy(input, request, dependencies, provider)?;
            PhysicalOperator::HybridSearch {
                input: Box::new(lower_operator(input, dependencies, provider)?),
                request: request.clone(),
                method: HybridSearchMethod::WeightedReciprocalRank,
                strategy,
                evidence,
            }
        }
        LogicalOperator::Join {
            kind,
            left,
            right,
            predicate,
            left_width,
            right_width,
        } => lower_join(
            left,
            right,
            LogicalJoinSpec {
                kind: *kind,
                predicate,
                left_width: *left_width,
                right_width: *right_width,
            },
            dependencies,
            provider,
        )?,
        LogicalOperator::Project { input, expressions } => {
            lower_project(input, expressions, dependencies, provider)?
        }
        LogicalOperator::Distinct { input } => PhysicalOperator::Distinct {
            input: Box::new(lower_operator(input, dependencies, provider)?),
            method: DistinctMethod::InMemory,
        },
        LogicalOperator::Aggregate {
            input,
            group_by,
            projection,
        } => PhysicalOperator::Aggregate {
            input: Box::new(lower_operator(input, dependencies, provider)?),
            group_by: group_by.clone(),
            projection: projection.clone(),
            method: AggregateMethod::InMemory,
        },
        LogicalOperator::Sort { input, keys } => PhysicalOperator::Sort {
            input: Box::new(lower_operator(input, dependencies, provider)?),
            keys: keys.clone(),
            method: SortMethod::InMemory,
        },
        LogicalOperator::Limit {
            input,
            limit,
            offset,
        } => PhysicalOperator::Limit {
            input: Box::new(lower_operator(input, dependencies, provider)?),
            limit: limit.clone(),
            offset: offset.clone(),
        },
        LogicalOperator::Insert { .. }
        | LogicalOperator::Update { .. }
        | LogicalOperator::Delete { .. } => lower_write(operator, dependencies, provider)?,
        LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_) => lower_command(operator),
        LogicalOperator::Explain { .. } => unreachable!("EXPLAIN is lowered at plan root"),
    })
}

fn lower_write(
    operator: &LogicalOperator,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<PhysicalOperator, PlanningError> {
    Ok(match operator {
        LogicalOperator::Insert {
            table_id,
            columns,
            input,
            returning,
        } => PhysicalOperator::Insert {
            table_id: *table_id,
            columns: columns.clone(),
            input: Box::new(lower_operator(input, dependencies, provider)?),
            returning: returning.clone(),
        },
        LogicalOperator::Update {
            table_id,
            input,
            assignments,
            returning,
        } => PhysicalOperator::Update {
            table_id: *table_id,
            input: Box::new(lower_operator(input, dependencies, provider)?),
            assignments: assignments.clone(),
            returning: returning.clone(),
        },
        LogicalOperator::Delete {
            table_id,
            input,
            returning,
        } => PhysicalOperator::Delete {
            table_id: *table_id,
            input: Box::new(lower_operator(input, dependencies, provider)?),
            returning: returning.clone(),
        },
        _ => unreachable!("write dispatcher passes only modifying operators"),
    })
}

fn lower_command(operator: &LogicalOperator) -> PhysicalOperator {
    match operator {
        LogicalOperator::CreateTable {
            if_not_exists,
            already_exists,
            name,
            columns,
        } => PhysicalOperator::CreateTable {
            if_not_exists: *if_not_exists,
            already_exists: *already_exists,
            name: name.clone(),
            columns: columns.clone(),
        },
        LogicalOperator::CreateIndex {
            if_not_exists,
            already_exists,
            unique,
            name,
            table_id,
            table_name,
            column_id,
            column_name,
        } => PhysicalOperator::CreateIndex {
            if_not_exists: *if_not_exists,
            already_exists: *already_exists,
            unique: *unique,
            name: name.clone(),
            table_id: *table_id,
            table_name: table_name.clone(),
            column_id: *column_id,
            column_name: column_name.clone(),
        },
        LogicalOperator::DropTable {
            if_exists,
            table_id,
            name,
        } => PhysicalOperator::DropTable {
            if_exists: *if_exists,
            table_id: *table_id,
            name: name.clone(),
        },
        LogicalOperator::DropIndex {
            if_exists,
            index_id,
            name,
        } => PhysicalOperator::DropIndex {
            if_exists: *if_exists,
            index_id: *index_id,
            name: name.clone(),
        },
        LogicalOperator::TransactionControl(action) => {
            PhysicalOperator::TransactionControl(*action)
        }
        LogicalOperator::Administration(command) => {
            PhysicalOperator::Administration(command.clone())
        }
        _ => unreachable!("command dispatcher passes only catalog/transaction operators"),
    }
}

const fn lower_table_scan(table_id: ObjectId) -> PhysicalOperator {
    PhysicalOperator::TableScan {
        table_id,
        access: TableAccessMethod::HeapScan,
    }
}

#[derive(Clone, Copy)]
struct LogicalJoinSpec<'a> {
    kind: JoinKind,
    predicate: &'a BoundExpression,
    left_width: u32,
    right_width: u32,
}

fn lower_join(
    left: &LogicalOperator,
    right: &LogicalOperator,
    spec: LogicalJoinSpec<'_>,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<PhysicalOperator, PlanningError> {
    let method = select_join_method(left, right, spec, dependencies, provider)?;
    Ok(PhysicalOperator::Join {
        kind: spec.kind,
        left: Box::new(lower_operator(left, dependencies, provider)?),
        right: Box::new(lower_operator(right, dependencies, provider)?),
        predicate: spec.predicate.clone(),
        left_width: spec.left_width,
        right_width: spec.right_width,
        method,
    })
}

fn select_join_method(
    left: &LogicalOperator,
    right: &LogicalOperator,
    spec: LogicalJoinSpec<'_>,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<JoinMethod, PlanningError> {
    let Some(shape) = equality_join_shape(spec.predicate, spec.left_width, spec.right_width) else {
        return Ok(JoinMethod::NestedLoop);
    };
    let left_rows = estimate_operator(left, dependencies, provider)?.output_rows;
    let right_rows = estimate_operator(right, dependencies, provider)?.output_rows;
    let (Some(left_rows), Some(right_rows)) = (left_rows.known(), right_rows.known()) else {
        return Ok(JoinMethod::NestedLoop);
    };
    let nested_work = left_rows.saturating_mul(right_rows);
    let hash_work = left_rows
        .saturating_add(right_rows)
        .saturating_add(HASH_JOIN_SETUP_ROWS);
    let index = index_join_candidate(
        spec.kind,
        right,
        shape,
        left_rows,
        right_rows,
        dependencies,
        provider,
    )?;
    Ok(
        if let Some((_, index_id, right_table_id)) =
            index.filter(|(index_work, _, _)| *index_work < nested_work && *index_work < hash_work)
        {
            JoinMethod::Index {
                left_ordinal: shape.left_ordinal,
                right_ordinal: shape.right_ordinal,
                index_id,
                right_table_id,
            }
        } else if hash_work < nested_work {
            JoinMethod::Hash {
                left_ordinal: shape.left_ordinal,
                right_ordinal: shape.right_ordinal,
            }
        } else {
            JoinMethod::NestedLoop
        },
    )
}

#[derive(Clone, Copy)]
struct EqualityJoinShape {
    left_ordinal: u32,
    right_ordinal: u32,
    right_table_id: ObjectId,
    right_column_id: coheryn_catalog::ColumnId,
}

fn equality_join_shape(
    predicate: &BoundExpression,
    left_width: u32,
    right_width: u32,
) -> Option<EqualityJoinShape> {
    let BoundExpressionKind::Binary {
        left,
        operator: BinaryOperator::Equal,
        right,
    } = &predicate.kind
    else {
        return None;
    };
    if left.data_type.logical_type != right.data_type.logical_type
        || left.data_type.logical_type.is_none()
    {
        return None;
    }
    let column = |expression: &BoundExpression| match expression.kind {
        BoundExpressionKind::Column {
            table_id,
            column_id,
            ordinal,
        } => Some((table_id, column_id, ordinal)),
        _ => None,
    };
    let (first, second) = (column(left)?, column(right)?);
    let classify = |left_column: (ObjectId, coheryn_catalog::ColumnId, u32),
                    right_column: (ObjectId, coheryn_catalog::ColumnId, u32)| {
        let (_, _, left_ordinal) = left_column;
        let (right_table_id, right_column_id, global_right_ordinal) = right_column;
        global_right_ordinal
            .checked_sub(left_width)
            .filter(|right_ordinal| *right_ordinal < right_width)
            .filter(|_| left_ordinal < left_width)
            .map(|right_ordinal| EqualityJoinShape {
                left_ordinal,
                right_ordinal,
                right_table_id,
                right_column_id,
            })
    };
    classify(first, second).or_else(|| classify(second, first))
}

fn index_join_candidate(
    kind: JoinKind,
    right: &LogicalOperator,
    shape: EqualityJoinShape,
    left_rows: u64,
    right_rows: u64,
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<Option<(u64, ObjectId, ObjectId)>, PlanningError> {
    if !matches!(
        kind,
        JoinKind::Inner | JoinKind::LeftOuter | JoinKind::LeftSemi | JoinKind::LeftAnti
    ) {
        return Ok(None);
    }
    let LogicalOperator::TableScan { table_id } = right else {
        return Ok(None);
    };
    if *table_id != shape.right_table_id {
        return Ok(None);
    }
    let Some(schema_version) = dependencies
        .iter()
        .find(|dependency| dependency.object_id == *table_id)
        .map(|dependency| dependency.schema_version)
    else {
        return Ok(None);
    };
    let Some(evidence) =
        provider.index_for_column(*table_id, schema_version, shape.right_column_id)
    else {
        return Ok(None);
    };
    if evidence.table_id != *table_id
        || evidence.schema_version != schema_version
        || evidence.column_id != shape.right_column_id
    {
        return Ok(None);
    }
    let matches_per_probe = if evidence.unique {
        1
    } else {
        let Some(statistics) = provider.table_statistics(*table_id, schema_version) else {
            return Ok(None);
        };
        validate_statistics(&statistics, *table_id, schema_version)?;
        let Some(column) = statistics
            .columns
            .iter()
            .find(|column| column.column_id == shape.right_column_id)
        else {
            return Ok(None);
        };
        let Some(distinct) = column.distinct_count.known().filter(|count| *count > 0) else {
            return Ok(None);
        };
        right_rows.saturating_add(distinct - 1) / distinct
    };
    Ok(Some((
        left_rows.saturating_mul(INDEX_PROBE_UNITS.saturating_add(matches_per_probe)),
        evidence.index_id,
        *table_id,
    )))
}

fn lower_project(
    input: &LogicalOperator,
    expressions: &[(BoundExpression, Option<String>)],
    dependencies: &[SchemaDependency],
    provider: &impl StatisticsProvider,
) -> Result<PhysicalOperator, PlanningError> {
    Ok(PhysicalOperator::Project {
        input: Box::new(lower_operator(input, dependencies, provider)?),
        expressions: expressions.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bind, lower, parse};
    use coheryn_catalog::{
        ColumnDescriptor, ColumnId, LogicalType, ObjectKind, OwnedObject, TableDescriptor,
    };
    use coheryn_page::PageId;

    #[derive(Clone)]
    struct FixedStatistics(TableStatistics);

    impl StatisticsProvider for FixedStatistics {
        fn table_statistics(
            &self,
            _table_id: ObjectId,
            _schema_version: u32,
        ) -> Option<TableStatistics> {
            Some(self.0.clone())
        }
    }

    #[test]
    fn selects_batch_for_unknown_heap_scan_and_preserves_dependencies() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse("SELECT DISTINCT id FROM events WHERE id > 0 LIMIT 2").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical = physicalize(&logical);
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        assert_eq!(physical.estimated_rows, CardinalityEstimate::Unknown);
        assert_eq!(physical.costs.direct, CostEstimate::Unknown);
        assert_eq!(physical.costs.batch, CostEstimate::Unknown);
        assert!(physical.is_compatible_with(&catalog));
        let PhysicalOperator::Limit { input, .. } = physical.root else {
            panic!("expected physical limit")
        };
        let PhysicalOperator::Distinct { input, method } = *input else {
            panic!("expected physical distinct")
        };
        assert_eq!(method, DistinctMethod::InMemory);
        assert!(matches!(*input, PhysicalOperator::Project { .. }));
    }

    #[test]
    fn keeps_constants_and_mutations_on_direct_execution() {
        let catalog = catalog();
        for sql in ["SELECT 1", "INSERT INTO events VALUES (1)", "BEGIN"] {
            let logical = lower(&bind(&parse(sql).unwrap(), &catalog).unwrap());
            assert_eq!(physicalize(&logical).execution_mode, ExecutionMode::Direct);
        }
    }

    #[test]
    fn explain_preserves_and_renders_the_authoritative_physical_plan() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse("EXPLAIN SELECT id FROM events WHERE id > 0").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical = physicalize(&logical);
        assert_eq!(physical.execution_mode, ExecutionMode::Direct);
        let PhysicalOperator::Explain { analyze, plan } = physical.root else {
            panic!("expected physical explain");
        };
        assert!(!analyze);
        assert_eq!(plan.execution_mode, ExecutionMode::Batch);
        let rows = render_physical_plan(&plan);
        assert_eq!(rows[0].section, "summary");
        assert_eq!(
            rows[0].detail,
            "execution_mode=batch estimated_rows=unknown"
        );
        assert!(rows.iter().any(|row| {
            row.section == "dependency" && row.detail == "object_id=1 schema_version=1"
        }));
        assert!(rows
            .iter()
            .any(|row| row.section == "plan" && row.detail == "Project expressions=1"));
        assert!(rows
            .iter()
            .any(|row| row.section == "plan"
                && row.detail == "    TableScan table_id=1 access=HeapScan"));
    }

    #[test]
    fn constant_false_filter_avoids_scan_but_retains_schema_dependency() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse("SELECT id FROM events WHERE 1 = 0").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical = physicalize(&logical);
        assert_eq!(physical.execution_mode, ExecutionMode::Direct);
        assert_eq!(physical.dependencies, logical.dependencies);
        assert_eq!(physical.normalization.empty_relations, 1);
        let PhysicalOperator::Project { input, .. } = physical.root else {
            panic!("expected projection")
        };
        assert!(matches!(*input, PhysicalOperator::Values { ref rows } if rows.is_empty()));
    }

    #[test]
    fn deterministic_costs_choose_direct_only_for_a_demonstrably_small_scan() {
        let catalog = catalog();
        let logical = lower(&bind(&parse("SELECT id FROM events").unwrap(), &catalog).unwrap());
        let small_plan =
            physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(1, 64)))
                .unwrap();
        assert_eq!(small_plan.estimated_rows, CardinalityEstimate::Known(1));
        assert_eq!(small_plan.execution_mode, ExecutionMode::Direct);
        assert_eq!(
            small_plan.costs,
            CostComparison {
                direct: CostEstimate::Known(PlanCost {
                    startup_units: 4,
                    cpu_units: 4,
                    page_reads: 1,
                    memory_bytes: 64,
                    total_units: 24,
                }),
                batch: CostEstimate::Known(PlanCost {
                    startup_units: 32,
                    cpu_units: 1,
                    page_reads: 1,
                    memory_bytes: 64,
                    total_units: 49,
                }),
            }
        );

        let large = FixedStatistics(table_statistics(100, 64));
        let first = physicalize_with_statistics(&logical, &large).unwrap();
        let second = physicalize_with_statistics(&logical, &large).unwrap();
        assert_eq!(first.execution_mode, ExecutionMode::Batch);
        assert_eq!(first.estimated_rows, CardinalityEstimate::Known(100));
        assert_eq!(first.costs, second.costs);
    }

    #[test]
    fn governed_sort_is_blocking_costed_and_forces_batch_scans() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse("SELECT id FROM events ORDER BY id DESC NULLS LAST").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical =
            physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(100, 64)))
                .unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        let CostEstimate::Known(batch) = physical.costs.batch else {
            panic!("expected known sort cost")
        };
        assert_eq!(batch.cpu_units, 800);
        assert_eq!(batch.memory_bytes, 6_400);
        let PhysicalOperator::Sort {
            input,
            keys,
            method,
        } = physical.root
        else {
            panic!("expected physical sort")
        };
        assert_eq!(method, SortMethod::InMemory);
        assert_eq!(keys[0].ordinal, 0);
        assert!(matches!(*input, PhysicalOperator::Project { .. }));
    }

    #[test]
    fn governed_aggregation_is_blocking_costed_and_forces_batch_scans() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse("SELECT id, COUNT(*) FROM events GROUP BY id").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical =
            physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(100, 64)))
                .unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        assert_eq!(physical.estimated_rows, CardinalityEstimate::Known(100));
        let CostEstimate::Known(batch) = physical.costs.batch else {
            panic!("expected known aggregate cost")
        };
        assert_eq!(batch.cpu_units, 200);
        assert_eq!(batch.memory_bytes, 6_400);
        let PhysicalOperator::Project { input, .. } = physical.root else {
            panic!("expected final aggregate projection")
        };
        let PhysicalOperator::Aggregate {
            input,
            group_by,
            projection,
            method,
        } = *input
        else {
            panic!("expected physical aggregate")
        };
        assert_eq!(method, AggregateMethod::InMemory);
        assert_eq!(group_by.len(), 1);
        assert_eq!(projection.len(), 2);
        assert!(matches!(*input, PhysicalOperator::TableScan { .. }));

        let scalar =
            lower(&bind(&parse("SELECT COUNT(*) FROM events").unwrap(), &catalog).unwrap());
        let scalar =
            physicalize_with_statistics(&scalar, &FixedStatistics(table_statistics(100, 64)))
                .unwrap();
        assert_eq!(scalar.estimated_rows, CardinalityEstimate::Known(1));
        assert_eq!(scalar.execution_mode, ExecutionMode::Batch);
    }

    #[test]
    fn cost_selected_hash_join_retains_conservative_plan_costing_and_forces_batch() {
        let catalog = catalog();
        let logical = lower(
            &bind(
                &parse(
                    "SELECT left_side.id, right_side.id FROM events left_side \
                     JOIN events right_side ON left_side.id = right_side.id",
                )
                .unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical =
            physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(100, 64)))
                .unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        assert_eq!(physical.estimated_rows, CardinalityEstimate::Known(10_000));
        let CostEstimate::Known(batch) = physical.costs.batch else {
            panic!("expected known join cost")
        };
        assert_eq!(batch.cpu_units, 10_200);
        assert_eq!(batch.page_reads, 2);
        assert_eq!(batch.memory_bytes, 1_280_000);
        let PhysicalOperator::Project { input, .. } = physical.root else {
            panic!("expected projection")
        };
        let PhysicalOperator::Join { method, .. } = *input else {
            panic!("expected join")
        };
        assert_eq!(
            method,
            JoinMethod::Hash {
                left_ordinal: 0,
                right_ordinal: 0
            }
        );
    }

    #[test]
    fn hash_join_selection_requires_equality_shape_and_sufficient_known_work() {
        let catalog = catalog();
        for (predicate, rows, expected) in [
            (
                "left_side.id = right_side.id",
                100,
                JoinMethod::Hash {
                    left_ordinal: 0,
                    right_ordinal: 0,
                },
            ),
            (
                "right_side.id = left_side.id",
                100,
                JoinMethod::Hash {
                    left_ordinal: 0,
                    right_ordinal: 0,
                },
            ),
            ("left_side.id > right_side.id", 100, JoinMethod::NestedLoop),
            ("left_side.id = left_side.id", 100, JoinMethod::NestedLoop),
            ("left_side.id = right_side.id", 2, JoinMethod::NestedLoop),
        ] {
            let sql = format!(
                "SELECT left_side.id FROM events left_side JOIN events right_side ON {predicate}"
            );
            let logical = lower(&bind(&parse(&sql).unwrap(), &catalog).unwrap());
            let physical =
                physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(rows, 64)))
                    .unwrap();
            let PhysicalOperator::Project { input, .. } = physical.root else {
                panic!("expected projection");
            };
            let PhysicalOperator::Join { method, .. } = *input else {
                panic!("expected join");
            };
            assert_eq!(method, expected, "{predicate} with {rows} rows");
        }

        let logical = lower(
            &bind(
                &parse("SELECT l.id FROM events l JOIN events r ON l.id = r.id").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let physical = physicalize(&logical);
        let PhysicalOperator::Project { input, .. } = physical.root else {
            panic!("expected projection");
        };
        assert!(matches!(
            *input,
            PhysicalOperator::Join {
                method: JoinMethod::NestedLoop,
                ..
            }
        ));
    }

    #[test]
    fn join_kind_costing_uses_conservative_preserved_side_bounds() {
        let catalog = catalog();
        for (kind, expected_rows) in [
            ("LEFT JOIN", 10_100),
            ("RIGHT JOIN", 10_100),
            ("FULL JOIN", 10_200),
            ("LEFT SEMI JOIN", 100),
            ("LEFT ANTI JOIN", 100),
        ] {
            let sql = format!(
                "SELECT left_side.id FROM events left_side {kind} events right_side \
                 ON left_side.id = right_side.id"
            );
            let logical = lower(&bind(&parse(&sql).unwrap(), &catalog).unwrap());
            let physical =
                physicalize_with_statistics(&logical, &FixedStatistics(table_statistics(100, 64)))
                    .unwrap();
            assert_eq!(
                physical.estimated_rows,
                CardinalityEstimate::Known(expected_rows),
                "{kind}"
            );
            assert_eq!(physical.execution_mode, ExecutionMode::Batch, "{kind}");
        }
    }

    #[test]
    fn rejects_statistics_from_the_wrong_schema_identity() {
        let catalog = catalog();
        let logical = lower(&bind(&parse("SELECT id FROM events").unwrap(), &catalog).unwrap());
        let mut statistics = table_statistics(1, 64);
        statistics.schema_version = 2;
        assert_eq!(
            physicalize_with_statistics(&logical, &FixedStatistics(statistics)),
            Err(PlanningError::Statistics(
                StatisticsError::WrongStatisticsIdentity
            ))
        );
    }

    fn table_statistics(rows: u64, average_row_bytes: u64) -> TableStatistics {
        TableStatistics {
            table_id: ObjectId::new(1).unwrap(),
            schema_version: 1,
            row_count: CardinalityEstimate::Known(rows),
            average_row_bytes: Some(average_row_bytes),
            columns: Vec::new(),
        }
    }

    fn catalog() -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        SystemCatalogSnapshot {
            generation: 1,
            next_object_id: 2,
            next_column_id: 2,
            objects: vec![OwnedObject {
                object_id: table_id,
                kind: ObjectKind::Table,
                root: PageId(20),
                pages: vec![PageId(20)],
            }],
            tables: vec![TableDescriptor {
                object_id: table_id,
                schema_version: 1,
                name: "events".into(),
                row_directory_root: PageId(20),
                columns: vec![ColumnDescriptor {
                    column_id: ColumnId::new(1).unwrap(),
                    ordinal: 0,
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            }],
            indexes: Vec::new(),
            statistics: Vec::new(),
            vector_segments: Vec::new(),
            hnsw_indexes: Vec::new(),
            full_text_indexes: Vec::new(),
            ai_objects: Vec::new(),
        }
    }
}
