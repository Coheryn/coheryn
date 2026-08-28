use crate::batch::row_size;
use crate::{
    physicalize, render_physical_plan, AggregateFunction, BinaryOperator, BoundColumnDefinition,
    BoundExpression, BoundExpressionKind, BoundHybridSearch, BoundOrderKey, JoinKind, JoinMethod,
    Literal, LogicalOutput, LogicalPlan, NullOrdering, PhysicalOperator, PhysicalPlan,
    SortDirection, UnaryOperator,
};
use coheryn_candidate::AuthorizedCandidateSet;
use coheryn_catalog::{LogicalType, ObjectId};
use coheryn_types::RowId;
use coheryn_vector::VectorReference;
use std::cmp::Ordering as SortOrdering;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Scalar value crossing the SQL execution boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarValue {
    /// SQL NULL.
    Null,
    /// Boolean scalar.
    Boolean(bool),
    /// Signed 64-bit integer.
    Int64(i64),
    /// Unsigned 64-bit integer.
    UInt64(u64),
    /// IEEE-754 binary64 value.
    Float64(f64),
    /// UTF-8 text.
    Text(String),
    /// Arbitrary bytes.
    Blob(Vec<u8>),
    /// Stable generation-qualified vector record reference.
    Vector(VectorReference),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum JoinKey {
    Boolean(bool),
    Int64(i64),
    UInt64(u64),
    Float64(u64),
    Text(String),
    Blob(Vec<u8>),
}

pub(crate) fn join_key(value: &ScalarValue) -> Option<JoinKey> {
    match value {
        ScalarValue::Null | ScalarValue::Vector(_) => None,
        ScalarValue::Boolean(value) => Some(JoinKey::Boolean(*value)),
        ScalarValue::Int64(value) => Some(JoinKey::Int64(*value)),
        ScalarValue::UInt64(value) => Some(JoinKey::UInt64(*value)),
        ScalarValue::Float64(value) if value.is_nan() => None,
        ScalarValue::Float64(value) if *value == 0.0 => Some(JoinKey::Float64(0)),
        ScalarValue::Float64(value) => Some(JoinKey::Float64(value.to_bits())),
        ScalarValue::Text(value) => Some(JoinKey::Text(value.clone())),
        ScalarValue::Blob(value) => Some(JoinKey::Blob(value.clone())),
    }
}

pub(crate) fn join_key_size(key: &JoinKey) -> usize {
    std::mem::size_of::<JoinKey>().saturating_add(match key {
        JoinKey::Text(value) => value.len(),
        JoinKey::Blob(value) => value.len(),
        _ => 0,
    })
}

/// Explicit one-based positional parameter values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Parameters {
    values: Vec<ScalarValue>,
}

impl Parameters {
    /// Creates positional parameters where the first value binds `?`/`$1`.
    pub fn new(values: Vec<ScalarValue>) -> Self {
        Self { values }
    }

    fn get(&self, slot: u32) -> Option<&ScalarValue> {
        usize::try_from(slot)
            .ok()
            .and_then(|slot| slot.checked_sub(1))
            .and_then(|index| self.values.get(index))
    }
}

/// Thread-safe cooperative query cancellation signal.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    /// Requests cancellation. Operators observe this at bounded work intervals.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Returns whether cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Materialized row from the initial direct executor.
#[derive(Clone, Debug, PartialEq)]
pub struct ResultRow {
    /// Values in logical output order.
    pub values: Vec<ScalarValue>,
}

/// Complete direct-execution result.
#[derive(Clone, Debug, PartialEq)]
pub struct QueryResult {
    /// Typed output schema.
    pub columns: Vec<LogicalOutput>,
    /// Materialized rows. The later batch interface streams bounded chunks.
    pub rows: Vec<ResultRow>,
    /// Rows affected by DDL/DML when no `RETURNING` rows are emitted.
    pub rows_affected: u64,
}

/// One storage row supplied to the direct executor.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectRow {
    /// Stable logical row identity used by update and delete.
    pub row_id: u64,
    /// Values in current catalog ordinal order.
    pub values: Vec<ScalarValue>,
}

/// Stable, validated metadata required to create one secondary index.
#[derive(Clone, Copy, Debug)]
pub struct DirectIndexDefinition<'a> {
    /// Authored index name.
    pub name: &'a str,
    /// Stable owning table identity.
    pub table_id: ObjectId,
    /// Authored table name.
    pub table_name: &'a str,
    /// Stable key-column identity.
    pub column_id: coheryn_catalog::ColumnId,
    /// Authored column name.
    pub column_name: &'a str,
    /// Enforce non-NULL uniqueness.
    pub unique: bool,
    /// Suppress a concurrent duplicate-name result.
    pub if_not_exists: bool,
}

/// Runtime services used by storage-independent direct operators.
pub trait DirectContext {
    /// Returns snapshot-visible table tuples in stable row-ID order.
    ///
    /// # Errors
    ///
    /// Returns an execution error when the object is absent or cannot be read.
    fn scan(&self, table_id: ObjectId) -> Result<Vec<DirectRow>, ExecutionError>;

    /// Returns at most `limit` rows strictly after `after_row_id`.
    ///
    /// The default preserves compatibility for contexts without a native
    /// cursor. Storage runtimes should override it to avoid full materialization.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::scan`].
    fn scan_after(
        &self,
        table_id: ObjectId,
        after_row_id: Option<u64>,
        limit: usize,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        Ok(self
            .scan(table_id)?
            .into_iter()
            .filter(|row| after_row_id.map_or(true, |after| row.row_id > after))
            .take(limit)
            .collect())
    }

    /// Returns snapshot-visible rows for one equality key through an executable index.
    ///
    /// # Errors
    ///
    /// Returns an execution error when the access path is absent, stale, corrupt,
    /// or unsupported by the context.
    fn lookup_index(
        &self,
        index_id: ObjectId,
        _table_id: ObjectId,
        _value: &ScalarValue,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        Err(ExecutionError::Context(format!(
            "index object {index_id:?} is unavailable"
        )))
    }

    /// Executes one bound hybrid request over an authorization-certified scope.
    ///
    /// # Errors
    ///
    /// Returns an execution error when semantic sources are unavailable or the
    /// context cannot preserve the requested authorization/snapshot boundary.
    fn hybrid_search(
        &self,
        request: &BoundHybridSearch,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        let _ = (request, authorized);
        Err(ExecutionError::UnsupportedOperator)
    }

    /// Inserts one tuple and returns its complete stored representation.
    ///
    /// # Errors
    ///
    /// Returns an execution error for an invalid tuple or storage failure.
    fn insert(
        &self,
        table_id: ObjectId,
        columns: &[crate::BoundTargetColumn],
        values: &[ScalarValue],
    ) -> Result<DirectRow, ExecutionError>;

    /// Replaces one identified tuple with the supplied complete row.
    ///
    /// # Errors
    ///
    /// Returns an execution error for conflicts, invalid values, or storage failure.
    fn update(
        &self,
        table_id: ObjectId,
        row_id: u64,
        values: &[ScalarValue],
    ) -> Result<(), ExecutionError>;

    /// Deletes one identified tuple.
    ///
    /// # Errors
    ///
    /// Returns an execution error for conflicts or storage failure.
    fn delete(&self, table_id: ObjectId, row_id: u64) -> Result<(), ExecutionError>;

    /// Creates a catalog table from validated logical metadata.
    ///
    /// # Errors
    ///
    /// Returns an execution error when catalog publication fails.
    fn create_table(
        &self,
        name: &str,
        columns: &[BoundColumnDefinition],
    ) -> Result<(), ExecutionError>;

    /// Builds and publishes a validated single-column secondary index.
    ///
    /// # Errors
    ///
    /// Returns an execution error when identity revalidation or publication fails.
    fn create_index(&self, definition: DirectIndexDefinition<'_>) -> Result<(), ExecutionError> {
        let _ = definition;
        Err(ExecutionError::UnsupportedOperator)
    }

    /// Drops a catalog table by authored name.
    ///
    /// # Errors
    ///
    /// Returns an execution error when catalog publication fails.
    fn drop_table(&self, name: &str) -> Result<(), ExecutionError>;

    /// Drops a catalog index by its stable identity and authored name.
    ///
    /// # Errors
    ///
    /// Returns an execution error when identity revalidation or publication fails.
    fn drop_index(
        &self,
        index_id: ObjectId,
        name: &str,
        if_exists: bool,
    ) -> Result<(), ExecutionError> {
        let _ = (index_id, name, if_exists);
        Err(ExecutionError::UnsupportedOperator)
    }

    /// Executes one governed database administration command.
    ///
    /// # Errors
    ///
    /// Returns an execution error when the context cannot establish the
    /// required transaction boundary or the administration operation fails.
    fn administer(&self, command: &crate::AdministrationCommand) -> Result<(), ExecutionError> {
        let _ = command;
        Err(ExecutionError::UnsupportedOperator)
    }
}

/// Compatibility entry point that physicalizes and executes a logical plan.
///
/// # Errors
///
/// Returns [`ExecutionError`] for stale plans, cancellation, missing/invalid
/// parameters, expression failures, unsupported operators, or context failure.
pub fn execute_direct(
    plan: &LogicalPlan,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<QueryResult, ExecutionError> {
    execute_physical_direct(&physicalize(plan), context, parameters, cancellation)
}

/// Executes an authoritative physical operator tree through the direct path.
///
/// # Errors
///
/// Returns [`ExecutionError`] for cancellation, missing/invalid parameters,
/// expression failures, unsupported operators, or context failure.
pub fn execute_physical_direct(
    plan: &PhysicalPlan,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<QueryResult, ExecutionError> {
    check_cancelled(cancellation)?;
    let (rows, rows_affected) = execute_operator(&plan.root, context, parameters, cancellation)?;
    Ok(QueryResult {
        columns: plan.output.clone(),
        rows: rows
            .into_iter()
            .map(|row| ResultRow { values: row.values })
            .collect(),
        rows_affected,
    })
}

#[allow(clippy::too_many_lines)] // Central exhaustive dispatch is clearer as one authoritative match.
fn execute_operator(
    operator: &PhysicalOperator,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    check_cancelled(cancellation)?;
    if let Some(result) = execute_catalog_operator(operator, context) {
        return result;
    }
    match operator {
        PhysicalOperator::TableScan { table_id, .. } => execute_scan(*table_id, context),
        PhysicalOperator::Values { rows } => execute_values(rows, parameters, cancellation),
        PhysicalOperator::Filter { input, predicate } => {
            execute_filter(input, predicate, context, parameters, cancellation)
        }
        PhysicalOperator::CandidateFilter {
            input, candidates, ..
        } => execute_candidate_filter(input, candidates, context, cancellation),
        PhysicalOperator::HybridSearch {
            input,
            request,
            strategy,
            ..
        } => execute_hybrid_search(input, request, *strategy, context, parameters, cancellation),
        PhysicalOperator::Join { .. } => {
            execute_join_operator(operator, context, parameters, cancellation)
        }
        PhysicalOperator::Project { input, expressions } => {
            execute_project(input, expressions, context, parameters, cancellation)
        }
        PhysicalOperator::Distinct { input, .. } => {
            execute_distinct(input, context, parameters, cancellation)
        }
        PhysicalOperator::Aggregate {
            input,
            group_by,
            projection,
            ..
        } => execute_aggregate(
            input,
            group_by,
            projection,
            context,
            parameters,
            cancellation,
        ),
        PhysicalOperator::Sort { input, keys, .. } => {
            execute_sort(input, keys, context, parameters, cancellation)
        }
        PhysicalOperator::Limit {
            input,
            limit,
            offset,
        } => execute_limit(
            input,
            limit.as_ref(),
            offset.as_ref(),
            context,
            parameters,
            cancellation,
        ),
        PhysicalOperator::Insert {
            table_id,
            columns,
            input,
            returning,
        } => execute_insert(
            *table_id,
            columns,
            input,
            returning,
            context,
            parameters,
            cancellation,
        ),
        PhysicalOperator::Update {
            table_id,
            input,
            assignments,
            returning,
        } => execute_update(
            *table_id,
            input,
            assignments,
            returning,
            context,
            parameters,
            cancellation,
        ),
        PhysicalOperator::Delete {
            table_id,
            input,
            returning,
        } => execute_delete(
            *table_id,
            input,
            returning,
            context,
            parameters,
            cancellation,
        ),
        PhysicalOperator::CreateTable { .. }
        | PhysicalOperator::CreateIndex { .. }
        | PhysicalOperator::DropTable { .. }
        | PhysicalOperator::DropIndex { .. } => unreachable!("catalog operator dispatched"),
        PhysicalOperator::TransactionControl(_) => Err(ExecutionError::UnsupportedOperator),
        PhysicalOperator::Administration(_) => unreachable!("administration operator dispatched"),
        PhysicalOperator::Explain { analyze, plan } => {
            execute_explain(*analyze, plan, context, parameters, cancellation)
        }
    }
}

fn execute_explain(
    analyze: bool,
    plan: &PhysicalPlan,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let mut diagnostics = render_physical_plan(plan);
    if analyze {
        let started = Instant::now();
        let (rows, rows_affected) =
            execute_operator(&plan.root, context, parameters, cancellation)?;
        diagnostics.push(crate::ExplainRow {
            section: "actual".into(),
            detail: format!(
                "rows={} rows_affected={rows_affected} elapsed_ns={}",
                rows.len(),
                started.elapsed().as_nanos()
            ),
        });
    }
    Ok((
        diagnostics
            .into_iter()
            .map(|row| ExecutionRow {
                row_id: None,
                values: vec![
                    ScalarValue::Text(row.section),
                    ScalarValue::Text(row.detail),
                ],
            })
            .collect(),
        0,
    ))
}

fn execute_catalog_operator(
    operator: &PhysicalOperator,
    context: &dyn DirectContext,
) -> Option<Result<(Vec<ExecutionRow>, u64), ExecutionError>> {
    match operator {
        PhysicalOperator::CreateTable {
            if_not_exists,
            already_exists,
            name,
            columns,
        } => Some(execute_create_table(
            *if_not_exists,
            *already_exists,
            name,
            columns,
            context,
        )),
        PhysicalOperator::CreateIndex {
            if_not_exists,
            already_exists,
            unique,
            name,
            table_id,
            table_name,
            column_id,
            column_name,
        } => Some(execute_create_index(
            *if_not_exists,
            *already_exists,
            *unique,
            name,
            *table_id,
            table_name,
            *column_id,
            column_name,
            context,
        )),
        PhysicalOperator::DropTable {
            if_exists,
            table_id,
            name,
        } => Some(execute_drop_table(*if_exists, *table_id, name, context)),
        PhysicalOperator::DropIndex {
            if_exists,
            index_id,
            name,
        } => Some(execute_drop_index(*if_exists, *index_id, name, context)),
        PhysicalOperator::Administration(command) => {
            Some(context.administer(command).map(|()| (Vec::new(), 0)))
        }
        _ => None,
    }
}

fn execute_create_table(
    if_not_exists: bool,
    already_exists: bool,
    name: &str,
    columns: &[BoundColumnDefinition],
    context: &dyn DirectContext,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    if !(if_not_exists && already_exists) {
        context.create_table(name, columns)?;
    }
    Ok((Vec::new(), 0))
}

fn execute_drop_table(
    if_exists: bool,
    table_id: Option<ObjectId>,
    name: &str,
    context: &dyn DirectContext,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    if !(if_exists && table_id.is_none()) {
        context.drop_table(name)?;
    }
    Ok((Vec::new(), 0))
}

#[allow(clippy::too_many_arguments)]
fn execute_create_index(
    if_not_exists: bool,
    already_exists: bool,
    unique: bool,
    name: &str,
    table_id: ObjectId,
    table_name: &str,
    column_id: coheryn_catalog::ColumnId,
    column_name: &str,
    context: &dyn DirectContext,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    if !(if_not_exists && already_exists) {
        context.create_index(DirectIndexDefinition {
            name,
            table_id,
            table_name,
            column_id,
            column_name,
            unique,
            if_not_exists,
        })?;
    }
    Ok((Vec::new(), 0))
}

fn execute_drop_index(
    if_exists: bool,
    index_id: Option<ObjectId>,
    name: &str,
    context: &dyn DirectContext,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    if let Some(index_id) = index_id {
        context.drop_index(index_id, name, if_exists)?;
    } else if !if_exists {
        return Err(ExecutionError::Context(format!(
            "index '{name}' disappeared after binding"
        )));
    }
    Ok((Vec::new(), 0))
}

#[derive(Clone, Debug, PartialEq)]
struct ExecutionRow {
    row_id: Option<u64>,
    values: Vec<ScalarValue>,
}

fn execute_join_operator(
    operator: &PhysicalOperator,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let PhysicalOperator::Join {
        kind,
        method,
        left,
        right,
        predicate,
        left_width,
        right_width,
        ..
    } = operator
    else {
        unreachable!("join dispatcher passes only join operators");
    };
    if let JoinMethod::Index {
        left_ordinal,
        index_id,
        right_table_id,
        ..
    } = method
    {
        return execute_index_join(
            left,
            *kind,
            predicate,
            *left_ordinal,
            *index_id,
            *right_table_id,
            *left_width as usize,
            *right_width as usize,
            context,
            parameters,
            cancellation,
        );
    }
    execute_join(
        left,
        right,
        JoinExecutionSpec {
            kind: *kind,
            method: *method,
            predicate,
            left_width: *left_width as usize,
            right_width: *right_width as usize,
        },
        context,
        parameters,
        cancellation,
    )
}

fn execute_scan(
    table_id: ObjectId,
    context: &dyn DirectContext,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    Ok((
        context
            .scan(table_id)?
            .into_iter()
            .map(|row| ExecutionRow {
                row_id: Some(row.row_id),
                values: row.values,
            })
            .collect(),
        0,
    ))
}

fn execute_values(
    rows: &[Vec<BoundExpression>],
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let mut output = Vec::with_capacity(rows.len());
    for row in rows {
        check_cancelled(cancellation)?;
        output.push(ExecutionRow {
            row_id: None,
            values: evaluate_many(row, &[], parameters)?,
        });
    }
    Ok((output, 0))
}

fn execute_filter(
    input: &PhysicalOperator,
    predicate: &BoundExpression,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    let mut output = Vec::new();
    for row in rows {
        check_cancelled(cancellation)?;
        if evaluate(predicate, &row.values, parameters)? == ScalarValue::Boolean(true) {
            output.push(row);
        }
    }
    Ok((output, affected))
}

fn execute_candidate_filter(
    input: &PhysicalOperator,
    candidates: &AuthorizedCandidateSet<RowId>,
    context: &dyn DirectContext,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let PhysicalOperator::TableScan { table_id, .. } = input else {
        return Err(ExecutionError::MissingRowIdentity);
    };
    let (rows, affected) = execute_scan(*table_id, context)?;
    let mut output = Vec::with_capacity(rows.len().min(candidates.len()));
    for row in rows {
        check_cancelled(cancellation)?;
        let row_id = row.row_id.ok_or(ExecutionError::MissingRowIdentity)?;
        let row_id = RowId::new(row_id).ok_or(ExecutionError::MissingRowIdentity)?;
        if candidates.contains(row_id) {
            output.push(row);
        }
    }
    Ok((output, affected))
}

fn execute_hybrid_search(
    input: &PhysicalOperator,
    request: &BoundHybridSearch,
    strategy: crate::HybridCandidateStrategy,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let rows = execute_hybrid_rows(input, request, strategy, context, parameters, cancellation)?;
    Ok((
        rows.into_iter()
            .map(|row| ExecutionRow {
                row_id: Some(row.row_id),
                values: row.values,
            })
            .collect(),
        0,
    ))
}

pub(crate) fn execute_hybrid_rows(
    input: &PhysicalOperator,
    request: &BoundHybridSearch,
    strategy: crate::HybridCandidateStrategy,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<Vec<DirectRow>, ExecutionError> {
    if strategy == crate::HybridCandidateStrategy::SemanticFirst {
        check_cancelled(cancellation)?;
        let certified =
            semantic_authorization_scope(input).ok_or(ExecutionError::MissingAuthorizationScope)?;
        return context.hybrid_search(request, certified);
    }
    let certified = authorization_scope(input).ok_or(ExecutionError::MissingAuthorizationScope)?;
    let (filtered, _) = execute_operator(input, context, parameters, cancellation)?;
    let visible = filtered
        .into_iter()
        .map(|row| row.row_id.ok_or(ExecutionError::MissingRowIdentity))
        .collect::<Result<HashSet<_>, _>>()?;
    let authorized = certified.retain(|candidate| visible.contains(&candidate.identity.get()));
    context.hybrid_search(request, &authorized)
}

fn semantic_authorization_scope(
    operator: &PhysicalOperator,
) -> Option<&AuthorizedCandidateSet<RowId>> {
    let PhysicalOperator::CandidateFilter {
        input, candidates, ..
    } = operator
    else {
        return None;
    };
    matches!(input.as_ref(), PhysicalOperator::TableScan { .. }).then_some(candidates)
}

fn authorization_scope(operator: &PhysicalOperator) -> Option<&AuthorizedCandidateSet<RowId>> {
    match operator {
        PhysicalOperator::CandidateFilter { candidates, .. } => Some(candidates),
        PhysicalOperator::Filter { input, .. } => authorization_scope(input),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct JoinExecutionSpec<'a> {
    kind: JoinKind,
    method: JoinMethod,
    predicate: &'a BoundExpression,
    left_width: usize,
    right_width: usize,
}

fn execute_join(
    left: &PhysicalOperator,
    right: &PhysicalOperator,
    spec: JoinExecutionSpec<'_>,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let JoinExecutionSpec {
        kind,
        method,
        predicate,
        left_width,
        right_width,
    } = spec;
    if let JoinMethod::Hash {
        left_ordinal,
        right_ordinal,
    } = method
    {
        if left_ordinal as usize >= left_width || right_ordinal as usize >= right_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
    }
    let (left_rows, left_affected) = execute_operator(left, context, parameters, cancellation)?;
    let (right_rows, right_affected) = execute_operator(right, context, parameters, cancellation)?;
    for right in &right_rows {
        if right.values.len() != right_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
    }
    let hash_index = build_direct_hash_index(method, &right_rows, cancellation)?;
    let mut output = Vec::new();
    let mut matched_right = vec![false; right_rows.len()];
    let row_context = JoinRowContext {
        kind,
        predicate,
        right_rows: &right_rows,
        parameters,
        cancellation,
    };
    for left in left_rows {
        if left.values.len() != left_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
        let left_matched = match method {
            JoinMethod::NestedLoop => row_context.match_left(
                &left,
                0..right_rows.len(),
                &mut output,
                &mut matched_right,
            )?,
            JoinMethod::Hash { left_ordinal, .. } => {
                let key = left.values.get(left_ordinal as usize).and_then(join_key);
                let candidates: &[usize] = key
                    .as_ref()
                    .and_then(|key| hash_index.as_ref()?.get(key))
                    .map_or(&[][..], Vec::as_slice);
                row_context.match_left(
                    &left,
                    candidates.iter().copied(),
                    &mut output,
                    &mut matched_right,
                )?
            }
            JoinMethod::Index { .. } => unreachable!("index joins use the probe executor"),
        };
        match kind {
            JoinKind::LeftOuter | JoinKind::FullOuter if !left_matched => {
                let mut values = left.values;
                values.extend(std::iter::repeat(ScalarValue::Null).take(right_width));
                output.push(ExecutionRow {
                    row_id: None,
                    values,
                });
            }
            JoinKind::LeftAnti if !left_matched => output.push(ExecutionRow {
                row_id: None,
                values: left.values,
            }),
            _ => {}
        }
    }
    if matches!(kind, JoinKind::RightOuter | JoinKind::FullOuter) {
        for (right, matched) in right_rows.into_iter().zip(matched_right) {
            if !matched {
                let mut values = vec![ScalarValue::Null; left_width];
                values.extend(right.values);
                output.push(ExecutionRow {
                    row_id: None,
                    values,
                });
            }
        }
    }
    Ok((
        output,
        left_affected
            .checked_add(right_affected)
            .ok_or(ExecutionError::AffectedRowOverflow)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn execute_index_join(
    left: &PhysicalOperator,
    kind: JoinKind,
    predicate: &BoundExpression,
    left_ordinal: u32,
    index_id: ObjectId,
    right_table_id: ObjectId,
    left_width: usize,
    right_width: usize,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    if left_ordinal as usize >= left_width {
        return Err(ExecutionError::ResultWidthMismatch);
    }
    let (left_rows, affected) = execute_operator(left, context, parameters, cancellation)?;
    let mut output = Vec::new();
    for left in left_rows {
        check_cancelled(cancellation)?;
        if left.values.len() != left_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
        let key = &left.values[left_ordinal as usize];
        let candidates = context.lookup_index(index_id, right_table_id, key)?;
        let mut matched = false;
        for right in candidates {
            check_cancelled(cancellation)?;
            if right.values.len() != right_width {
                return Err(ExecutionError::ResultWidthMismatch);
            }
            let mut values = Vec::with_capacity(left_width + right_width);
            values.extend_from_slice(&left.values);
            values.extend(right.values);
            if evaluate(predicate, &values, parameters)? == ScalarValue::Boolean(true) {
                matched = true;
                match kind {
                    JoinKind::Inner | JoinKind::LeftOuter => {
                        output.push(ExecutionRow {
                            row_id: None,
                            values,
                        });
                    }
                    JoinKind::LeftSemi => {
                        output.push(ExecutionRow {
                            row_id: None,
                            values: left.values.clone(),
                        });
                        break;
                    }
                    JoinKind::LeftAnti => break,
                    JoinKind::RightOuter | JoinKind::FullOuter => {
                        return Err(ExecutionError::Context(
                            "index join cannot execute right/full outer semantics".into(),
                        ));
                    }
                }
            }
        }
        match kind {
            JoinKind::LeftOuter if !matched => {
                let mut values = left.values;
                values.extend(std::iter::repeat(ScalarValue::Null).take(right_width));
                output.push(ExecutionRow {
                    row_id: None,
                    values,
                });
            }
            JoinKind::LeftAnti if !matched => output.push(ExecutionRow {
                row_id: None,
                values: left.values,
            }),
            _ => {}
        }
    }
    Ok((output, affected))
}

fn build_direct_hash_index(
    method: JoinMethod,
    right_rows: &[ExecutionRow],
    cancellation: &CancellationToken,
) -> Result<Option<HashMap<JoinKey, Vec<usize>>>, ExecutionError> {
    let JoinMethod::Hash { right_ordinal, .. } = method else {
        return Ok(None);
    };
    let mut index = HashMap::<JoinKey, Vec<usize>>::new();
    for (row_index, row) in right_rows.iter().enumerate() {
        check_cancelled(cancellation)?;
        if let Some(key) = row.values.get(right_ordinal as usize).and_then(join_key) {
            index.entry(key).or_default().push(row_index);
        }
    }
    Ok(Some(index))
}

struct JoinRowContext<'a> {
    kind: JoinKind,
    predicate: &'a BoundExpression,
    right_rows: &'a [ExecutionRow],
    parameters: &'a Parameters,
    cancellation: &'a CancellationToken,
}

impl JoinRowContext<'_> {
    fn match_left(
        &self,
        left: &ExecutionRow,
        candidates: impl Iterator<Item = usize>,
        output: &mut Vec<ExecutionRow>,
        matched_right: &mut [bool],
    ) -> Result<bool, ExecutionError> {
        let mut left_matched = false;
        for right_index in candidates {
            check_cancelled(self.cancellation)?;
            let right = &self.right_rows[right_index];
            let mut values = Vec::with_capacity(left.values.len() + right.values.len());
            values.extend_from_slice(&left.values);
            values.extend_from_slice(&right.values);
            if evaluate(self.predicate, &values, self.parameters)? == ScalarValue::Boolean(true) {
                left_matched = true;
                matched_right[right_index] = true;
                match self.kind {
                    JoinKind::Inner
                    | JoinKind::LeftOuter
                    | JoinKind::RightOuter
                    | JoinKind::FullOuter => output.push(ExecutionRow {
                        row_id: None,
                        values,
                    }),
                    JoinKind::LeftSemi => {
                        output.push(ExecutionRow {
                            row_id: None,
                            values: left.values.clone(),
                        });
                        break;
                    }
                    JoinKind::LeftAnti => break,
                }
            }
        }
        Ok(left_matched)
    }
}

fn execute_project(
    input: &PhysicalOperator,
    expressions: &[(BoundExpression, Option<String>)],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    let mut output = Vec::with_capacity(rows.len());
    for row in rows {
        check_cancelled(cancellation)?;
        output.push(project_returning(expressions, &row.values, parameters)?);
    }
    Ok((output, affected))
}

fn execute_distinct(
    input: &PhysicalOperator,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    let mut output = Vec::new();
    for row in rows {
        check_cancelled(cancellation)?;
        if !output
            .iter()
            .any(|existing: &ExecutionRow| existing.values == row.values)
        {
            output.push(ExecutionRow {
                row_id: None,
                values: row.values,
            });
        }
    }
    Ok((output, affected))
}

fn execute_aggregate(
    input: &PhysicalOperator,
    group_by: &[BoundExpression],
    projection: &[(BoundExpression, Option<String>)],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    let rows = rows
        .into_iter()
        .map(|row| ResultRow { values: row.values })
        .collect();
    let output = aggregate_rows(rows, group_by, projection, parameters, cancellation, None)?;
    Ok((
        output
            .into_iter()
            .map(|row| ExecutionRow {
                row_id: None,
                values: row.values,
            })
            .collect(),
        affected,
    ))
}

enum AggregateState {
    Group(ScalarValue),
    Count(u64),
    Sum(Option<ScalarValue>),
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
}

struct AggregateGroup {
    keys: Vec<ScalarValue>,
    states: Vec<AggregateState>,
}

pub(crate) fn aggregate_rows(
    rows: Vec<ResultRow>,
    group_by: &[BoundExpression],
    projection: &[(BoundExpression, Option<String>)],
    parameters: &Parameters,
    cancellation: &CancellationToken,
    max_memory_bytes: Option<usize>,
) -> Result<Vec<ResultRow>, ExecutionError> {
    let mut groups = Vec::<AggregateGroup>::new();
    for row in rows {
        check_cancelled(cancellation)?;
        let keys = evaluate_many(group_by, &row.values, parameters)?;
        let index = groups
            .iter()
            .position(|group| group_values_equal(&group.keys, &keys));
        let index = if let Some(index) = index {
            index
        } else {
            groups.push(AggregateGroup {
                keys,
                states: initialize_aggregate_states(projection, Some(&row.values), parameters)?,
            });
            groups.len() - 1
        };
        update_aggregate_states(
            &mut groups[index].states,
            projection,
            &row.values,
            parameters,
        )?;
        enforce_aggregate_budget(&groups, max_memory_bytes)?;
    }
    if groups.is_empty() && group_by.is_empty() {
        groups.push(AggregateGroup {
            keys: Vec::new(),
            states: initialize_aggregate_states(projection, None, parameters)?,
        });
        enforce_aggregate_budget(&groups, max_memory_bytes)?;
    }
    Ok(groups
        .into_iter()
        .map(|group| ResultRow {
            values: group.states.into_iter().map(finish_aggregate).collect(),
        })
        .collect())
}

fn initialize_aggregate_states(
    projection: &[(BoundExpression, Option<String>)],
    row: Option<&[ScalarValue]>,
    parameters: &Parameters,
) -> Result<Vec<AggregateState>, ExecutionError> {
    projection
        .iter()
        .map(|(expression, _)| match &expression.kind {
            BoundExpressionKind::Aggregate { function, .. } => Ok(match function {
                AggregateFunction::Count => AggregateState::Count(0),
                AggregateFunction::Sum => AggregateState::Sum(None),
                AggregateFunction::Min => AggregateState::Min(None),
                AggregateFunction::Max => AggregateState::Max(None),
            }),
            _ => row.map_or(Err(ExecutionError::UnsupportedOperator), |row| {
                evaluate(expression, row, parameters).map(AggregateState::Group)
            }),
        })
        .collect()
}

fn update_aggregate_states(
    states: &mut [AggregateState],
    projection: &[(BoundExpression, Option<String>)],
    row: &[ScalarValue],
    parameters: &Parameters,
) -> Result<(), ExecutionError> {
    for (state, (expression, _)) in states.iter_mut().zip(projection) {
        let BoundExpressionKind::Aggregate {
            function,
            expression,
        } = &expression.kind
        else {
            continue;
        };
        let value = expression
            .as_ref()
            .map(|expression| evaluate(expression, row, parameters))
            .transpose()?;
        match (state, function, value) {
            (AggregateState::Count(count), AggregateFunction::Count, None) => {
                *count = count
                    .checked_add(1)
                    .ok_or(ExecutionError::NumericOverflow)?;
            }
            (AggregateState::Count(count), AggregateFunction::Count, Some(value))
                if value != ScalarValue::Null =>
            {
                *count = count
                    .checked_add(1)
                    .ok_or(ExecutionError::NumericOverflow)?;
            }
            (AggregateState::Sum(sum), AggregateFunction::Sum, Some(value))
                if value != ScalarValue::Null =>
            {
                *sum = Some(match sum.take() {
                    Some(current) => arithmetic(current, BinaryOperator::Add, value)?,
                    None => value,
                });
            }
            (AggregateState::Min(current), AggregateFunction::Min, Some(value))
                if value != ScalarValue::Null =>
            {
                if current
                    .as_ref()
                    .map_or(true, |old| aggregate_order(&value, old).is_lt())
                {
                    *current = Some(value);
                }
            }
            (AggregateState::Max(current), AggregateFunction::Max, Some(value))
                if value != ScalarValue::Null =>
            {
                if current
                    .as_ref()
                    .map_or(true, |old| aggregate_order(&value, old).is_gt())
                {
                    *current = Some(value);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn finish_aggregate(state: AggregateState) -> ScalarValue {
    match state {
        AggregateState::Group(value) => value,
        AggregateState::Count(value) => ScalarValue::UInt64(value),
        AggregateState::Sum(value) | AggregateState::Min(value) | AggregateState::Max(value) => {
            value.unwrap_or(ScalarValue::Null)
        }
    }
}

fn group_values_equal(left: &[ScalarValue], right: &[ScalarValue]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| match (left, right) {
                (ScalarValue::Float64(left), ScalarValue::Float64(right)) => {
                    let zero_bits = |value: f64| value.to_bits() << 1 == 0;
                    (left.is_nan() && right.is_nan())
                        || left.to_bits() == right.to_bits()
                        || (zero_bits(*left) && zero_bits(*right))
                }
                _ => left == right,
            })
}

fn aggregate_order(left: &ScalarValue, right: &ScalarValue) -> SortOrdering {
    match (left, right) {
        (ScalarValue::Boolean(left), ScalarValue::Boolean(right)) => left.cmp(right),
        (ScalarValue::Int64(left), ScalarValue::Int64(right)) => left.cmp(right),
        (ScalarValue::UInt64(left), ScalarValue::UInt64(right)) => left.cmp(right),
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => left.total_cmp(right),
        (ScalarValue::Text(left), ScalarValue::Text(right)) => left.cmp(right),
        (ScalarValue::Blob(left), ScalarValue::Blob(right)) => left.cmp(right),
        _ => SortOrdering::Equal,
    }
}

fn enforce_aggregate_budget(
    groups: &[AggregateGroup],
    max_memory_bytes: Option<usize>,
) -> Result<(), ExecutionError> {
    let Some(maximum) = max_memory_bytes else {
        return Ok(());
    };
    let state_bytes = groups.iter().try_fold(0_usize, |total, group| {
        std::mem::size_of::<AggregateGroup>()
            .checked_add(
                std::mem::size_of::<AggregateState>()
                    .checked_mul(group.states.len())
                    .ok_or(ExecutionError::ResourceLimitExceeded)?,
            )
            .and_then(|size| total.checked_add(size))
            .ok_or(ExecutionError::ResourceLimitExceeded)
    })?;
    let retained = groups.iter().try_fold(state_bytes, |total, group| {
        group
            .keys
            .iter()
            .chain(group.states.iter().filter_map(|state| match state {
                AggregateState::Group(value)
                | AggregateState::Sum(Some(value))
                | AggregateState::Min(Some(value))
                | AggregateState::Max(Some(value)) => Some(value),
                AggregateState::Count(_)
                | AggregateState::Sum(None)
                | AggregateState::Min(None)
                | AggregateState::Max(None) => None,
            }))
            .try_fold(total, |total, value| {
                row_size(&ResultRow {
                    values: vec![value.clone()],
                })
                .and_then(|size| {
                    total
                        .checked_add(size)
                        .ok_or(ExecutionError::ResourceLimitExceeded)
                })
            })
    })?;
    if retained > maximum {
        Err(ExecutionError::ResourceLimitExceeded)
    } else {
        Ok(())
    }
}

fn execute_sort(
    input: &PhysicalOperator,
    keys: &[BoundOrderKey],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (mut rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    for row in &rows {
        check_cancelled(cancellation)?;
        validate_sort_row(&row.values, keys)?;
    }
    let mut cancelled = false;
    rows.sort_by(|left, right| {
        if cancellation.is_cancelled() {
            cancelled = true;
            SortOrdering::Equal
        } else {
            compare_sort_rows(&left.values, &right.values, keys)
        }
    });
    if cancelled {
        return Err(ExecutionError::Cancelled);
    }
    Ok((rows, affected))
}

pub(crate) fn validate_sort_row(
    row: &[ScalarValue],
    keys: &[BoundOrderKey],
) -> Result<(), ExecutionError> {
    for key in keys {
        let ordinal =
            usize::try_from(key.ordinal).map_err(|_| ExecutionError::MissingColumn(key.ordinal))?;
        let value = row
            .get(ordinal)
            .ok_or(ExecutionError::MissingColumn(key.ordinal))?;
        match key.data_type.logical_type {
            Some(logical_type) => validate_value(value, logical_type, key.data_type.nullable)?,
            None if *value == ScalarValue::Null => {}
            None => return Err(ExecutionError::TypeMismatch),
        }
    }
    Ok(())
}

pub(crate) fn compare_sort_rows(
    left: &[ScalarValue],
    right: &[ScalarValue],
    keys: &[BoundOrderKey],
) -> SortOrdering {
    for key in keys {
        let ordinal = usize::try_from(key.ordinal).expect("validated sort ordinal");
        let ordering = compare_sort_value(&left[ordinal], &right[ordinal], *key);
        if ordering != SortOrdering::Equal {
            return ordering;
        }
    }
    SortOrdering::Equal
}

fn compare_sort_value(left: &ScalarValue, right: &ScalarValue, key: BoundOrderKey) -> SortOrdering {
    let ordering = match (left, right) {
        (ScalarValue::Null, ScalarValue::Null) => SortOrdering::Equal,
        (ScalarValue::Null, _) => {
            return if key.null_ordering == NullOrdering::First {
                SortOrdering::Less
            } else {
                SortOrdering::Greater
            };
        }
        (_, ScalarValue::Null) => {
            return if key.null_ordering == NullOrdering::First {
                SortOrdering::Greater
            } else {
                SortOrdering::Less
            };
        }
        (ScalarValue::Boolean(left), ScalarValue::Boolean(right)) => left.cmp(right),
        (ScalarValue::Int64(left), ScalarValue::Int64(right)) => left.cmp(right),
        (ScalarValue::UInt64(left), ScalarValue::UInt64(right)) => left.cmp(right),
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => left.total_cmp(right),
        (ScalarValue::Text(left), ScalarValue::Text(right)) => left.cmp(right),
        (ScalarValue::Blob(left), ScalarValue::Blob(right)) => left.cmp(right),
        _ => unreachable!("sort rows were type-validated"),
    };
    if key.direction == SortDirection::Descending {
        ordering.reverse()
    } else {
        ordering
    }
}

fn execute_limit(
    input: &PhysicalOperator,
    limit: Option<&BoundExpression>,
    offset: Option<&BoundExpression>,
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (rows, affected) = execute_operator(input, context, parameters, cancellation)?;
    let offset = offset
        .map(|value| evaluate_count(value, parameters))
        .transpose()?
        .unwrap_or(0);
    let limit = limit
        .map(|value| evaluate_count(value, parameters))
        .transpose()?
        .unwrap_or(usize::MAX);
    Ok((
        rows.into_iter().skip(offset).take(limit).collect(),
        affected,
    ))
}

fn execute_insert(
    table_id: ObjectId,
    columns: &[crate::BoundTargetColumn],
    input: &PhysicalOperator,
    returning: &[(BoundExpression, Option<String>)],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (input, _) = execute_operator(input, context, parameters, cancellation)?;
    let affected = affected_count(input.len())?;
    for row in &input {
        for (column, value) in columns.iter().zip(&row.values) {
            validate_value(value, column.logical_type, column.nullable)?;
        }
    }
    let mut output = Vec::with_capacity(input.len());
    for row in input {
        check_cancelled(cancellation)?;
        let inserted = context.insert(table_id, columns, &row.values)?;
        if !returning.is_empty() {
            output.push(project_returning(returning, &inserted.values, parameters)?);
        }
    }
    Ok((output, affected))
}

fn execute_update(
    table_id: ObjectId,
    input: &PhysicalOperator,
    assignments: &[crate::BoundAssignment],
    returning: &[(BoundExpression, Option<String>)],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (input, _) = execute_operator(input, context, parameters, cancellation)?;
    let affected = affected_count(input.len())?;
    let mut pending = Vec::with_capacity(input.len());
    for row in input {
        check_cancelled(cancellation)?;
        let row_id = row.row_id.ok_or(ExecutionError::MissingRowIdentity)?;
        let mut values = row.values.clone();
        for assignment in assignments {
            let ordinal = usize::try_from(assignment.target.ordinal)
                .map_err(|_| ExecutionError::MissingColumn(assignment.target.ordinal))?;
            let value = evaluate(&assignment.value, &row.values, parameters)?;
            validate_value(
                &value,
                assignment.target.logical_type,
                assignment.target.nullable,
            )?;
            *values
                .get_mut(ordinal)
                .ok_or(ExecutionError::MissingColumn(assignment.target.ordinal))? = value;
        }
        let returned = if returning.is_empty() {
            None
        } else {
            Some(project_returning(returning, &values, parameters)?)
        };
        pending.push((row_id, values, returned));
    }
    let mut output = Vec::with_capacity(pending.len());
    for (row_id, values, returned) in pending {
        check_cancelled(cancellation)?;
        context.update(table_id, row_id, &values)?;
        if let Some(returned) = returned {
            output.push(returned);
        }
    }
    Ok((output, affected))
}

fn execute_delete(
    table_id: ObjectId,
    input: &PhysicalOperator,
    returning: &[(BoundExpression, Option<String>)],
    context: &dyn DirectContext,
    parameters: &Parameters,
    cancellation: &CancellationToken,
) -> Result<(Vec<ExecutionRow>, u64), ExecutionError> {
    let (input, _) = execute_operator(input, context, parameters, cancellation)?;
    let affected = affected_count(input.len())?;
    let mut pending = Vec::with_capacity(input.len());
    for row in input {
        check_cancelled(cancellation)?;
        let row_id = row.row_id.ok_or(ExecutionError::MissingRowIdentity)?;
        let returned = if returning.is_empty() {
            None
        } else {
            Some(project_returning(returning, &row.values, parameters)?)
        };
        pending.push((row_id, returned));
    }
    let mut output = Vec::with_capacity(pending.len());
    for (row_id, returned) in pending {
        check_cancelled(cancellation)?;
        context.delete(table_id, row_id)?;
        if let Some(returned) = returned {
            output.push(returned);
        }
    }
    Ok((output, affected))
}

fn project_returning(
    expressions: &[(BoundExpression, Option<String>)],
    values: &[ScalarValue],
    parameters: &Parameters,
) -> Result<ExecutionRow, ExecutionError> {
    Ok(ExecutionRow {
        row_id: None,
        values: expressions
            .iter()
            .map(|(expression, _)| evaluate(expression, values, parameters))
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn affected_count(count: usize) -> Result<u64, ExecutionError> {
    u64::try_from(count).map_err(|_| ExecutionError::AffectedRowOverflow)
}

fn validate_value(
    value: &ScalarValue,
    logical_type: LogicalType,
    nullable: bool,
) -> Result<(), ExecutionError> {
    match (value, logical_type) {
        (ScalarValue::Null, _) if nullable => Ok(()),
        (ScalarValue::Boolean(_), LogicalType::Boolean)
        | (ScalarValue::Int64(_), LogicalType::Int64)
        | (ScalarValue::UInt64(_), LogicalType::UInt64)
        | (ScalarValue::Float64(_), LogicalType::Float64)
        | (ScalarValue::Text(_), LogicalType::Text)
        | (ScalarValue::Blob(_), LogicalType::Blob) => Ok(()),
        _ => Err(ExecutionError::TypeMismatch),
    }
}

pub(crate) fn evaluate_many(
    expressions: &[BoundExpression],
    row: &[ScalarValue],
    parameters: &Parameters,
) -> Result<Vec<ScalarValue>, ExecutionError> {
    expressions
        .iter()
        .map(|expression| evaluate(expression, row, parameters))
        .collect()
}

pub(crate) fn evaluate(
    expression: &BoundExpression,
    row: &[ScalarValue],
    parameters: &Parameters,
) -> Result<ScalarValue, ExecutionError> {
    match &expression.kind {
        BoundExpressionKind::Literal(literal) => {
            literal_value(literal, expression.data_type.logical_type)
        }
        BoundExpressionKind::Parameter(slot) => parameters
            .get(*slot)
            .cloned()
            .ok_or(ExecutionError::MissingParameter(*slot)),
        BoundExpressionKind::Column { ordinal, .. } => usize::try_from(*ordinal)
            .ok()
            .and_then(|ordinal| row.get(ordinal))
            .cloned()
            .ok_or(ExecutionError::MissingColumn(*ordinal)),
        BoundExpressionKind::AggregateOutput { ordinal } => {
            row.get(*ordinal).cloned().ok_or_else(|| {
                ExecutionError::MissingColumn(u32::try_from(*ordinal).unwrap_or(u32::MAX))
            })
        }
        BoundExpressionKind::Unary {
            operator,
            expression,
        } => evaluate_unary(*operator, evaluate(expression, row, parameters)?),
        BoundExpressionKind::Binary {
            left,
            operator,
            right,
        } => evaluate_binary(
            evaluate(left, row, parameters)?,
            *operator,
            evaluate(right, row, parameters)?,
        ),
        BoundExpressionKind::IsNull {
            expression,
            negated,
        } => {
            let is_null = evaluate(expression, row, parameters)? == ScalarValue::Null;
            Ok(ScalarValue::Boolean(if *negated {
                !is_null
            } else {
                is_null
            }))
        }
        BoundExpressionKind::Cast { expression, target } => {
            cast_value(evaluate(expression, row, parameters)?, *target)
        }
        BoundExpressionKind::ScalarFunction {
            function,
            arguments,
        } => evaluate_scalar_function(*function, evaluate_many(arguments, row, parameters)?),
        BoundExpressionKind::Aggregate { .. } => Err(ExecutionError::UnsupportedOperator),
    }
}

fn cast_value(value: ScalarValue, target: LogicalType) -> Result<ScalarValue, ExecutionError> {
    if value == ScalarValue::Null {
        return Ok(ScalarValue::Null);
    }
    match (value, target) {
        (value @ ScalarValue::Boolean(_), LogicalType::Boolean)
        | (value @ ScalarValue::Int64(_), LogicalType::Int64)
        | (value @ ScalarValue::UInt64(_), LogicalType::UInt64)
        | (value @ ScalarValue::Float64(_), LogicalType::Float64)
        | (value @ ScalarValue::Text(_), LogicalType::Text)
        | (value @ ScalarValue::Blob(_), LogicalType::Blob) => Ok(value),
        (ScalarValue::Int64(value), LogicalType::UInt64) => u64::try_from(value)
            .map(ScalarValue::UInt64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::UInt64(value), LogicalType::Int64) => i64::try_from(value)
            .map(ScalarValue::Int64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::Int64(value), LogicalType::Float64) => value
            .to_string()
            .parse()
            .map(ScalarValue::Float64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::UInt64(value), LogicalType::Float64) => value
            .to_string()
            .parse()
            .map(ScalarValue::Float64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::Text(value), LogicalType::Int64) => value
            .parse()
            .map(ScalarValue::Int64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::Text(value), LogicalType::UInt64) => value
            .parse()
            .map(ScalarValue::UInt64)
            .map_err(|_| ExecutionError::InvalidCast),
        (ScalarValue::Text(value), LogicalType::Float64) => value
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .map(ScalarValue::Float64)
            .ok_or(ExecutionError::InvalidCast),
        (ScalarValue::Text(value), LogicalType::Boolean) if value.eq_ignore_ascii_case("true") => {
            Ok(ScalarValue::Boolean(true))
        }
        (ScalarValue::Text(value), LogicalType::Boolean) if value.eq_ignore_ascii_case("false") => {
            Ok(ScalarValue::Boolean(false))
        }
        (ScalarValue::Boolean(value), LogicalType::Text) => {
            Ok(ScalarValue::Text(value.to_string()))
        }
        (ScalarValue::Int64(value), LogicalType::Text) => Ok(ScalarValue::Text(value.to_string())),
        (ScalarValue::UInt64(value), LogicalType::Text) => Ok(ScalarValue::Text(value.to_string())),
        (ScalarValue::Float64(value), LogicalType::Text) => {
            Ok(ScalarValue::Text(value.to_string()))
        }
        _ => Err(ExecutionError::InvalidCast),
    }
}

fn evaluate_scalar_function(
    function: crate::ScalarFunction,
    mut arguments: Vec<ScalarValue>,
) -> Result<ScalarValue, ExecutionError> {
    let value = arguments.pop().ok_or(ExecutionError::TypeMismatch)?;
    if !arguments.is_empty() {
        return Err(ExecutionError::TypeMismatch);
    }
    if value == ScalarValue::Null {
        return Ok(ScalarValue::Null);
    }
    match (function, value) {
        (crate::ScalarFunction::Abs, ScalarValue::Int64(value)) => value
            .checked_abs()
            .map(ScalarValue::Int64)
            .ok_or(ExecutionError::NumericOverflow),
        (crate::ScalarFunction::Abs, value @ ScalarValue::UInt64(_)) => Ok(value),
        (crate::ScalarFunction::Abs, ScalarValue::Float64(value)) => {
            Ok(ScalarValue::Float64(value.abs()))
        }
        (crate::ScalarFunction::Length, ScalarValue::Text(value)) => u64::try_from(value.len())
            .map(ScalarValue::UInt64)
            .map_err(|_| ExecutionError::NumericOverflow),
        (crate::ScalarFunction::Length, ScalarValue::Blob(value)) => u64::try_from(value.len())
            .map(ScalarValue::UInt64)
            .map_err(|_| ExecutionError::NumericOverflow),
        (crate::ScalarFunction::Lower, ScalarValue::Text(value)) => {
            Ok(ScalarValue::Text(value.to_lowercase()))
        }
        (crate::ScalarFunction::Upper, ScalarValue::Text(value)) => {
            Ok(ScalarValue::Text(value.to_uppercase()))
        }
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn literal_value(
    literal: &Literal,
    logical_type: Option<LogicalType>,
) -> Result<ScalarValue, ExecutionError> {
    match literal {
        Literal::Null => Ok(ScalarValue::Null),
        Literal::Boolean(value) => Ok(ScalarValue::Boolean(*value)),
        Literal::String(value) => Ok(ScalarValue::Text(value.clone())),
        Literal::Number(value) if logical_type == Some(LogicalType::UInt64) => value
            .parse()
            .map(ScalarValue::UInt64)
            .map_err(|_| ExecutionError::InvalidLiteral),
        Literal::Number(value) if logical_type == Some(LogicalType::Float64) => value
            .parse()
            .map(ScalarValue::Float64)
            .map_err(|_| ExecutionError::InvalidLiteral),
        Literal::Number(value) => value
            .parse()
            .map(ScalarValue::Int64)
            .map_err(|_| ExecutionError::InvalidLiteral),
    }
}

fn evaluate_unary(
    operator: UnaryOperator,
    value: ScalarValue,
) -> Result<ScalarValue, ExecutionError> {
    if value == ScalarValue::Null {
        return Ok(ScalarValue::Null);
    }
    match (operator, value) {
        (UnaryOperator::Not, ScalarValue::Boolean(value)) => Ok(ScalarValue::Boolean(!value)),
        (
            UnaryOperator::Plus,
            value @ (ScalarValue::Int64(_) | ScalarValue::UInt64(_) | ScalarValue::Float64(_)),
        ) => Ok(value),
        (UnaryOperator::Minus, ScalarValue::Int64(value)) => value
            .checked_neg()
            .map(ScalarValue::Int64)
            .ok_or(ExecutionError::NumericOverflow),
        (UnaryOperator::Minus, ScalarValue::Float64(value)) => Ok(ScalarValue::Float64(-value)),
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn evaluate_binary(
    left: ScalarValue,
    operator: BinaryOperator,
    right: ScalarValue,
) -> Result<ScalarValue, ExecutionError> {
    match operator {
        BinaryOperator::And => boolean_and(left, right),
        BinaryOperator::Or => boolean_or(left, right),
        _ if left == ScalarValue::Null || right == ScalarValue::Null => Ok(ScalarValue::Null),
        BinaryOperator::Equal => Ok(ScalarValue::Boolean(left == right)),
        BinaryOperator::NotEqual => Ok(ScalarValue::Boolean(left != right)),
        BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual => compare(&left, operator, &right),
        BinaryOperator::Concatenate => match (left, right) {
            (ScalarValue::Text(mut left), ScalarValue::Text(right)) => {
                left.push_str(&right);
                Ok(ScalarValue::Text(left))
            }
            _ => Err(ExecutionError::TypeMismatch),
        },
        BinaryOperator::Add
        | BinaryOperator::Subtract
        | BinaryOperator::Multiply
        | BinaryOperator::Divide
        | BinaryOperator::Remainder => arithmetic(left, operator, right),
    }
}

fn boolean_and(left: ScalarValue, right: ScalarValue) -> Result<ScalarValue, ExecutionError> {
    match (left, right) {
        (ScalarValue::Boolean(false), ScalarValue::Boolean(_) | ScalarValue::Null)
        | (ScalarValue::Boolean(_) | ScalarValue::Null, ScalarValue::Boolean(false)) => {
            Ok(ScalarValue::Boolean(false))
        }
        (ScalarValue::Boolean(true), ScalarValue::Boolean(true)) => Ok(ScalarValue::Boolean(true)),
        (ScalarValue::Boolean(true) | ScalarValue::Null, ScalarValue::Null)
        | (ScalarValue::Null, ScalarValue::Boolean(true)) => Ok(ScalarValue::Null),
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn boolean_or(left: ScalarValue, right: ScalarValue) -> Result<ScalarValue, ExecutionError> {
    match (left, right) {
        (ScalarValue::Boolean(true), ScalarValue::Boolean(_) | ScalarValue::Null)
        | (ScalarValue::Boolean(_) | ScalarValue::Null, ScalarValue::Boolean(true)) => {
            Ok(ScalarValue::Boolean(true))
        }
        (ScalarValue::Boolean(false), ScalarValue::Boolean(false)) => {
            Ok(ScalarValue::Boolean(false))
        }
        (ScalarValue::Boolean(false) | ScalarValue::Null, ScalarValue::Null)
        | (ScalarValue::Null, ScalarValue::Boolean(false)) => Ok(ScalarValue::Null),
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn compare(
    left: &ScalarValue,
    operator: BinaryOperator,
    right: &ScalarValue,
) -> Result<ScalarValue, ExecutionError> {
    let ordering = match (left, right) {
        (ScalarValue::Int64(left), ScalarValue::Int64(right)) => left.partial_cmp(right),
        (ScalarValue::UInt64(left), ScalarValue::UInt64(right)) => left.partial_cmp(right),
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => left.partial_cmp(right),
        (ScalarValue::Text(left), ScalarValue::Text(right)) => left.partial_cmp(right),
        (ScalarValue::Blob(left), ScalarValue::Blob(right)) => left.partial_cmp(right),
        _ => return Err(ExecutionError::TypeMismatch),
    }
    .ok_or(ExecutionError::UnorderedComparison)?;
    let result = match operator {
        BinaryOperator::Less => ordering.is_lt(),
        BinaryOperator::LessEqual => ordering.is_le(),
        BinaryOperator::Greater => ordering.is_gt(),
        BinaryOperator::GreaterEqual => ordering.is_ge(),
        _ => return Err(ExecutionError::TypeMismatch),
    };
    Ok(ScalarValue::Boolean(result))
}

fn arithmetic(
    left: ScalarValue,
    operator: BinaryOperator,
    right: ScalarValue,
) -> Result<ScalarValue, ExecutionError> {
    match (left, right) {
        (ScalarValue::Int64(left), ScalarValue::Int64(right)) => integer(left, operator, right),
        (ScalarValue::UInt64(left), ScalarValue::UInt64(right)) => unsigned(left, operator, right),
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => {
            if matches!(operator, BinaryOperator::Divide | BinaryOperator::Remainder)
                && right == 0.0
            {
                return Err(ExecutionError::DivisionByZero);
            }
            let value = match operator {
                BinaryOperator::Add => left + right,
                BinaryOperator::Subtract => left - right,
                BinaryOperator::Multiply => left * right,
                BinaryOperator::Divide => left / right,
                BinaryOperator::Remainder => left % right,
                _ => return Err(ExecutionError::TypeMismatch),
            };
            if value.is_finite() {
                Ok(ScalarValue::Float64(value))
            } else {
                Err(ExecutionError::NumericOverflow)
            }
        }
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn integer(left: i64, operator: BinaryOperator, right: i64) -> Result<ScalarValue, ExecutionError> {
    let value = match operator {
        BinaryOperator::Add => left.checked_add(right),
        BinaryOperator::Subtract => left.checked_sub(right),
        BinaryOperator::Multiply => left.checked_mul(right),
        BinaryOperator::Divide => left.checked_div(right),
        BinaryOperator::Remainder => left.checked_rem(right),
        _ => return Err(ExecutionError::TypeMismatch),
    };
    value.map(ScalarValue::Int64).ok_or(if right == 0 {
        ExecutionError::DivisionByZero
    } else {
        ExecutionError::NumericOverflow
    })
}

fn unsigned(
    left: u64,
    operator: BinaryOperator,
    right: u64,
) -> Result<ScalarValue, ExecutionError> {
    let value = match operator {
        BinaryOperator::Add => left.checked_add(right),
        BinaryOperator::Subtract => left.checked_sub(right),
        BinaryOperator::Multiply => left.checked_mul(right),
        BinaryOperator::Divide => left.checked_div(right),
        BinaryOperator::Remainder => left.checked_rem(right),
        _ => return Err(ExecutionError::TypeMismatch),
    };
    value.map(ScalarValue::UInt64).ok_or(if right == 0 {
        ExecutionError::DivisionByZero
    } else {
        ExecutionError::NumericOverflow
    })
}

pub(crate) fn evaluate_count(
    expression: &BoundExpression,
    parameters: &Parameters,
) -> Result<usize, ExecutionError> {
    match evaluate(expression, &[], parameters)? {
        ScalarValue::Int64(value) if value >= 0 => {
            usize::try_from(value).map_err(|_| ExecutionError::InvalidLimit)
        }
        ScalarValue::UInt64(value) => {
            usize::try_from(value).map_err(|_| ExecutionError::InvalidLimit)
        }
        _ => Err(ExecutionError::InvalidLimit),
    }
}

fn check_cancelled(cancellation: &CancellationToken) -> Result<(), ExecutionError> {
    if cancellation.is_cancelled() {
        Err(ExecutionError::Cancelled)
    } else {
        Ok(())
    }
}

/// Direct planning/execution failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExecutionError {
    /// Cooperative cancellation was requested.
    Cancelled,
    /// Required one-based parameter was absent.
    MissingParameter(u32),
    /// A bound column ordinal was absent from an input row.
    MissingColumn(u32),
    /// A modifying operator received a row without stable storage identity.
    MissingRowIdentity,
    /// A modifying operator was executed without an explicit transaction.
    MissingTransaction,
    /// Administration commands require an autocommit/clean boundary.
    AdministrationInTransaction,
    /// Semantic retrieval requires an authorization-certified candidate scope.
    MissingAuthorizationScope,
    /// Runtime value did not match the bound type.
    TypeMismatch,
    /// Authored literal could not be represented.
    InvalidLiteral,
    /// Explicit cast could not represent or parse the source value.
    InvalidCast,
    /// Checked arithmetic overflowed.
    NumericOverflow,
    /// Integer or floating division/remainder used zero.
    DivisionByZero,
    /// Floating comparison involved an unordered value.
    UnorderedComparison,
    /// LIMIT/OFFSET was null, negative, nonintegral, or too large.
    InvalidLimit,
    /// One or more resource-budget limits were zero.
    InvalidBudget,
    /// Accounted query or row memory exceeded the configured limit.
    ResourceLimitExceeded,
    /// An executor row did not match the logical output width.
    ResultWidthMismatch,
    /// Affected-row count exceeded the public result representation.
    AffectedRowOverflow,
    /// Physical operator is not implemented by the current direct path.
    UnsupportedOperator,
    /// Runtime table/catalog service rejected an operation.
    Context(String),
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(formatter, "query was cancelled"),
            Self::MissingParameter(slot) => write!(formatter, "parameter ${slot} is missing"),
            Self::MissingColumn(ordinal) => write!(formatter, "input column {ordinal} is missing"),
            Self::MissingRowIdentity => write!(formatter, "input row has no storage identity"),
            Self::MissingTransaction => {
                write!(formatter, "modifying statement requires a transaction")
            }
            Self::AdministrationInTransaction => {
                write!(
                    formatter,
                    "administration statement cannot run inside a transaction"
                )
            }
            Self::MissingAuthorizationScope => {
                write!(
                    formatter,
                    "hybrid search requires an authorized candidate scope"
                )
            }
            Self::TypeMismatch => write!(formatter, "runtime value type mismatch"),
            Self::InvalidLiteral => write!(formatter, "invalid SQL literal"),
            Self::InvalidCast => write!(formatter, "invalid SQL cast"),
            Self::NumericOverflow => write!(formatter, "numeric overflow"),
            Self::DivisionByZero => write!(formatter, "division by zero"),
            Self::UnorderedComparison => write!(formatter, "unordered floating comparison"),
            Self::InvalidLimit => write!(formatter, "invalid LIMIT or OFFSET"),
            Self::InvalidBudget => write!(formatter, "execution budget limits must be nonzero"),
            Self::ResourceLimitExceeded => write!(formatter, "query memory budget exceeded"),
            Self::ResultWidthMismatch => {
                write!(formatter, "result row width does not match its schema")
            }
            Self::AffectedRowOverflow => write!(formatter, "affected-row count overflow"),
            Self::UnsupportedOperator => {
                write!(formatter, "physical operator is not executable yet")
            }
            Self::Context(message) => message.fmt(formatter),
        }
    }
}

impl Error for ExecutionError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_keys_preserve_sql_float_equality_boundaries() {
        assert_eq!(
            join_key(&ScalarValue::Float64(0.0)),
            join_key(&ScalarValue::Float64(-0.0))
        );
        assert_eq!(join_key(&ScalarValue::Float64(f64::NAN)), None);
        assert_eq!(join_key(&ScalarValue::Null), None);
    }
}
