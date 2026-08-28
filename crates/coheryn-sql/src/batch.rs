use crate::executor::{
    aggregate_rows, compare_sort_rows, evaluate, evaluate_count, evaluate_many,
    execute_hybrid_rows, join_key, join_key_size, validate_sort_row, JoinKey,
};
use crate::{
    execute_physical_direct, physicalize, BoundExpression, BoundHybridSearch, CancellationToken,
    DirectContext, ExecutionError, JoinKind, JoinMethod, LogicalOutput, LogicalPlan, Parameters,
    PhysicalOperator, PhysicalPlan, ResultRow, ScalarValue,
};
use coheryn_candidate::AuthorizedCandidateSet;
use coheryn_catalog::ObjectId;
use coheryn_types::RowId;
use std::collections::HashMap;
use std::sync::Arc;

/// Per-query memory and output-batch limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutionBudget {
    /// Maximum accounted bytes retained by one query working set.
    pub max_memory_bytes: usize,
    /// Preferred upper bound for one output batch.
    pub target_batch_bytes: usize,
    /// Hard upper bound for rows in one output batch.
    pub max_batch_rows: usize,
}

impl Default for ExecutionBudget {
    fn default() -> Self {
        Self {
            max_memory_bytes: 8 * 1024 * 1024,
            target_batch_bytes: 64 * 1024,
            max_batch_rows: 1024,
        }
    }
}

impl ExecutionBudget {
    fn validate(self) -> Result<Self, ExecutionError> {
        if self.max_memory_bytes == 0 || self.target_batch_bytes == 0 || self.max_batch_rows == 0 {
            return Err(ExecutionError::InvalidBudget);
        }
        Ok(self)
    }
}

/// Owned column vector with an explicit SQL-validity bitmap.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnVector {
    values: Vec<ScalarValue>,
    validity: Vec<u64>,
}

impl ColumnVector {
    /// Returns the number of values in the vector.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns whether the vector contains no values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the value at `index`, including [`ScalarValue::Null`].
    pub fn value(&self, index: usize) -> Option<&ScalarValue> {
        self.values.get(index)
    }

    /// Returns whether the value at `index` is non-NULL.
    pub fn is_valid(&self, index: usize) -> Option<bool> {
        self.values.get(index)?;
        Some((self.validity[index / 64] & (1_u64 << (index % 64))) != 0)
    }
}

/// One bounded, owned, column-oriented output batch.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordBatch {
    /// Column vectors in logical output order.
    pub columns: Vec<ColumnVector>,
    /// Number of rows shared by every column vector.
    pub row_count: usize,
}

/// Pull-based result of adaptive batch execution.
pub struct BatchResult<'a> {
    /// Typed output schema.
    pub columns: Vec<LogicalOutput>,
    /// Rows affected by DDL/DML.
    pub rows_affected: u64,
    source: BatchSource<'a>,
    pending: Option<ResultRow>,
    budget: ExecutionBudget,
}

impl BatchResult<'_> {
    /// Pulls the next bounded batch, or `None` after exhaustion.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError`] for cancellation, malformed row widths,
    /// arithmetic overflow, or a row larger than the memory budget.
    pub fn next_batch(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<RecordBatch>, ExecutionError> {
        let target = self
            .budget
            .target_batch_bytes
            .min(self.budget.max_memory_bytes);
        let mut rows = Vec::new();
        let mut bytes = 0_usize;
        while rows.len() < self.budget.max_batch_rows {
            if cancellation.is_cancelled() {
                return Err(ExecutionError::Cancelled);
            }
            let Some(row) = self.pull_row(cancellation)? else {
                break;
            };
            let size = row_size(&row)?;
            if size > self.budget.max_memory_bytes {
                return Err(ExecutionError::ResourceLimitExceeded);
            }
            let next_bytes = bytes
                .checked_add(size)
                .ok_or(ExecutionError::ResourceLimitExceeded)?;
            if !rows.is_empty() && next_bytes > target {
                self.pending = Some(row);
                break;
            }
            rows.push(row);
            bytes = next_bytes;
            if bytes >= target {
                break;
            }
        }
        if rows.is_empty() {
            Ok(None)
        } else {
            build_batch(&rows, self.columns.len()).map(Some)
        }
    }

    fn pull_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if self.pending.is_some() {
            return Ok(self.pending.take());
        }
        match &mut self.source {
            BatchSource::Streaming(source) => source.next_row(cancellation),
            BatchSource::Materialized(rows) => Ok(rows.next()),
        }
    }
}

enum BatchSource<'a> {
    Streaming(Box<dyn RowStream + 'a>),
    Materialized(std::vec::IntoIter<ResultRow>),
}

trait RowStream {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError>;
}

/// Executes a logical plan and exposes its output through adaptive owned batches.
///
/// Scan, values, filter, projection, distinct, and limit pipelines stream
/// without full result materialization. Modifying and catalog plans temporarily
/// use the direct conformance path until governed batch implementations exist.
///
/// # Errors
///
/// Returns [`ExecutionError`] for planning/execution failure, invalid budgets,
/// or an over-budget materialized fallback.
pub fn execute_batch<'a>(
    plan: &LogicalPlan,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    cancellation: &CancellationToken,
    budget: ExecutionBudget,
) -> Result<BatchResult<'a>, ExecutionError> {
    execute_physical_batch(
        &physicalize(plan),
        context,
        parameters,
        cancellation,
        budget,
    )
}

/// Executes an authoritative physical plan through adaptive owned batches.
///
/// Scan, values, filter, projection, distinct, and limit nodes stream without
/// full materialization. Modifying and catalog nodes use the native direct
/// physical executor as their governed conformance fallback.
///
/// # Errors
///
/// Returns [`ExecutionError`] for execution failure, invalid budgets, or an
/// over-budget materialized fallback.
pub fn execute_physical_batch<'a>(
    plan: &PhysicalPlan,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    cancellation: &CancellationToken,
    budget: ExecutionBudget,
) -> Result<BatchResult<'a>, ExecutionError> {
    let budget = budget.validate()?;
    if let Some(source) = build_stream(&plan.root, context, parameters, budget)? {
        return Ok(BatchResult {
            columns: plan.output.clone(),
            rows_affected: 0,
            source: BatchSource::Streaming(source),
            pending: None,
            budget,
        });
    }
    let result = execute_physical_direct(plan, context.as_ref(), parameters, cancellation)?;
    let accounted = result.rows.iter().try_fold(0_usize, |total, row| {
        total
            .checked_add(row_size(row)?)
            .ok_or(ExecutionError::ResourceLimitExceeded)
    })?;
    if accounted > budget.max_memory_bytes {
        return Err(ExecutionError::ResourceLimitExceeded);
    }
    Ok(BatchResult {
        columns: result.columns,
        rows_affected: result.rows_affected,
        source: BatchSource::Materialized(result.rows.into_iter()),
        pending: None,
        budget,
    })
}

#[allow(clippy::too_many_lines)] // Central exhaustive stream dispatch stays visibly authoritative.
fn build_stream<'a>(
    operator: &PhysicalOperator,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Result<Option<Box<dyn RowStream + 'a>>, ExecutionError> {
    let source: Box<dyn RowStream + 'a> = match operator {
        PhysicalOperator::TableScan { table_id, .. } => Box::new(ScanStream {
            context: Arc::clone(context),
            table_id: *table_id,
            after: None,
            exhausted: false,
        }),
        PhysicalOperator::Values { rows } => Box::new(ValuesStream {
            rows: rows.clone(),
            next: 0,
            parameters: parameters.clone(),
        }),
        PhysicalOperator::Filter { input, predicate } => {
            let Some(input) = build_stream(input, context, parameters, budget)? else {
                return Ok(None);
            };
            Box::new(FilterStream {
                input,
                predicate: predicate.clone(),
                parameters: parameters.clone(),
            })
        }
        PhysicalOperator::CandidateFilter {
            input, candidates, ..
        } => {
            let Some(stream) = build_candidate_stream(input, candidates, context) else {
                return Ok(None);
            };
            stream
        }
        PhysicalOperator::HybridSearch {
            input,
            request,
            strategy,
            ..
        } => build_hybrid_stream(input, request, *strategy, context, parameters, budget),
        PhysicalOperator::Join { .. } => {
            return build_join_operator(operator, context, parameters, budget);
        }
        PhysicalOperator::Project { input, expressions } => {
            let Some(input) = build_stream(input, context, parameters, budget)? else {
                return Ok(None);
            };
            Box::new(ProjectStream {
                input,
                expressions: expressions.clone(),
                parameters: parameters.clone(),
            })
        }
        PhysicalOperator::Distinct { input, .. } => {
            let Some(input) = build_stream(input, context, parameters, budget)? else {
                return Ok(None);
            };
            Box::new(DistinctStream {
                input,
                seen: Vec::new(),
                retained_bytes: 0,
                max_memory_bytes: budget.max_memory_bytes,
            })
        }
        PhysicalOperator::Aggregate {
            input,
            group_by,
            projection,
            ..
        } => {
            let Some(aggregate) =
                build_aggregate_stream(input, group_by, projection, context, parameters, budget)?
            else {
                return Ok(None);
            };
            aggregate
        }
        PhysicalOperator::Sort { input, keys, .. } => {
            let Some(sort) = build_sort_stream(input, keys, context, parameters, budget)? else {
                return Ok(None);
            };
            sort
        }
        PhysicalOperator::Limit {
            input,
            limit,
            offset,
        } => {
            let Some(input) = build_stream(input, context, parameters, budget)? else {
                return Ok(None);
            };
            Box::new(LimitStream {
                input,
                skip: offset
                    .as_ref()
                    .map(|value| evaluate_count(value, parameters))
                    .transpose()?
                    .unwrap_or(0),
                remaining: limit
                    .as_ref()
                    .map(|value| evaluate_count(value, parameters))
                    .transpose()?
                    .unwrap_or(usize::MAX),
            })
        }
        _ => return Ok(None),
    };
    Ok(Some(source))
}

fn build_hybrid_stream<'a>(
    input: &PhysicalOperator,
    request: &BoundHybridSearch,
    strategy: crate::HybridCandidateStrategy,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Box<dyn RowStream + 'a> {
    Box::new(HybridStream {
        input: input.clone(),
        request: request.clone(),
        strategy,
        context: Arc::clone(context),
        parameters: parameters.clone(),
        rows: None,
        max_memory_bytes: budget.max_memory_bytes,
    })
}

fn build_candidate_stream<'a>(
    input: &PhysicalOperator,
    candidates: &AuthorizedCandidateSet<RowId>,
    context: &Arc<dyn DirectContext + 'a>,
) -> Option<Box<dyn RowStream + 'a>> {
    let PhysicalOperator::TableScan { table_id, .. } = input else {
        return None;
    };
    Some(Box::new(CandidateScanStream {
        context: Arc::clone(context),
        table_id: *table_id,
        after: None,
        exhausted: false,
        candidates: candidates.clone(),
    }))
}

fn build_join_operator<'a>(
    operator: &PhysicalOperator,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Result<Option<Box<dyn RowStream + 'a>>, ExecutionError> {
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
    build_join_stream(
        left,
        right,
        JoinStreamSpec {
            kind: *kind,
            method: *method,
            predicate,
            left_width: *left_width as usize,
            right_width: *right_width as usize,
        },
        context,
        parameters,
        budget,
    )
}

#[derive(Clone, Copy)]
struct JoinStreamSpec<'a> {
    kind: JoinKind,
    method: JoinMethod,
    predicate: &'a BoundExpression,
    left_width: usize,
    right_width: usize,
}

fn build_join_stream<'a>(
    left: &PhysicalOperator,
    right: &PhysicalOperator,
    spec: JoinStreamSpec<'_>,
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Result<Option<Box<dyn RowStream + 'a>>, ExecutionError> {
    if let JoinMethod::Hash {
        left_ordinal,
        right_ordinal,
    } = spec.method
    {
        if left_ordinal as usize >= spec.left_width || right_ordinal as usize >= spec.right_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
    }
    if let JoinMethod::Index {
        left_ordinal,
        right_ordinal,
        ..
    } = spec.method
    {
        if left_ordinal as usize >= spec.left_width || right_ordinal as usize >= spec.right_width {
            return Err(ExecutionError::ResultWidthMismatch);
        }
    }
    let Some(left) = build_stream(left, context, parameters, budget)? else {
        return Ok(None);
    };
    if let JoinMethod::Index {
        left_ordinal,
        index_id,
        right_table_id,
        ..
    } = spec.method
    {
        return Ok(Some(Box::new(IndexJoinStream {
            left,
            context: Arc::clone(context),
            kind: spec.kind,
            predicate: spec.predicate.clone(),
            parameters: parameters.clone(),
            left_width: spec.left_width,
            right_width: spec.right_width,
            left_ordinal,
            index_id,
            right_table_id,
            current_left: None,
            candidates: Vec::new(),
            candidate_index: 0,
            current_left_matched: false,
            max_memory_bytes: budget.max_memory_bytes,
        })));
    }
    let Some(right) = build_stream(right, context, parameters, budget)? else {
        return Ok(None);
    };
    Ok(Some(Box::new(JoinStream {
        left,
        right,
        kind: spec.kind,
        method: spec.method,
        predicate: spec.predicate.clone(),
        parameters: parameters.clone(),
        left_width: spec.left_width,
        right_width: spec.right_width,
        right_rows: None,
        hash_index: matches!(spec.method, JoinMethod::Hash { .. }).then(HashMap::new),
        matched_right: Vec::new(),
        current_left: None,
        current_hash_key: None,
        current_left_matched: false,
        right_index: 0,
        unmatched_right_index: 0,
        left_exhausted: false,
        max_memory_bytes: budget.max_memory_bytes,
    })))
}

fn build_aggregate_stream<'a>(
    input: &PhysicalOperator,
    group_by: &[BoundExpression],
    projection: &[(BoundExpression, Option<String>)],
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Result<Option<Box<dyn RowStream + 'a>>, ExecutionError> {
    let Some(input) = build_stream(input, context, parameters, budget)? else {
        return Ok(None);
    };
    Ok(Some(Box::new(AggregateStream {
        input,
        group_by: group_by.to_vec(),
        projection: projection.to_vec(),
        parameters: parameters.clone(),
        rows: None,
        max_memory_bytes: budget.max_memory_bytes,
    })))
}

fn build_sort_stream<'a>(
    input: &PhysicalOperator,
    keys: &[crate::BoundOrderKey],
    context: &Arc<dyn DirectContext + 'a>,
    parameters: &Parameters,
    budget: ExecutionBudget,
) -> Result<Option<Box<dyn RowStream + 'a>>, ExecutionError> {
    let Some(input) = build_stream(input, context, parameters, budget)? else {
        return Ok(None);
    };
    Ok(Some(Box::new(SortStream {
        input,
        keys: keys.to_vec(),
        rows: None,
        max_memory_bytes: budget.max_memory_bytes,
    })))
}

struct ScanStream<'a> {
    context: Arc<dyn DirectContext + 'a>,
    table_id: ObjectId,
    after: Option<u64>,
    exhausted: bool,
}

struct CandidateScanStream<'a> {
    context: Arc<dyn DirectContext + 'a>,
    table_id: ObjectId,
    after: Option<u64>,
    exhausted: bool,
    candidates: AuthorizedCandidateSet<RowId>,
}

impl RowStream for CandidateScanStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        while !self.exhausted {
            if cancellation.is_cancelled() {
                return Err(ExecutionError::Cancelled);
            }
            let mut rows = self.context.scan_after(self.table_id, self.after, 1)?;
            let Some(row) = rows.pop() else {
                self.exhausted = true;
                return Ok(None);
            };
            self.after = Some(row.row_id);
            let row_id = RowId::new(row.row_id).ok_or(ExecutionError::MissingRowIdentity)?;
            if self.candidates.contains(row_id) {
                return Ok(Some(ResultRow { values: row.values }));
            }
        }
        Ok(None)
    }
}

impl RowStream for ScanStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if self.exhausted {
            return Ok(None);
        }
        if cancellation.is_cancelled() {
            return Err(ExecutionError::Cancelled);
        }
        let mut rows = self.context.scan_after(self.table_id, self.after, 1)?;
        let Some(row) = rows.pop() else {
            self.exhausted = true;
            return Ok(None);
        };
        self.after = Some(row.row_id);
        Ok(Some(ResultRow { values: row.values }))
    }
}

struct ValuesStream {
    rows: Vec<Vec<BoundExpression>>,
    next: usize,
    parameters: Parameters,
}

impl RowStream for ValuesStream {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if cancellation.is_cancelled() {
            return Err(ExecutionError::Cancelled);
        }
        let Some(expressions) = self.rows.get(self.next) else {
            return Ok(None);
        };
        self.next += 1;
        Ok(Some(ResultRow {
            values: evaluate_many(expressions, &[], &self.parameters)?,
        }))
    }
}

struct FilterStream<'a> {
    input: Box<dyn RowStream + 'a>,
    predicate: BoundExpression,
    parameters: Parameters,
}

impl RowStream for FilterStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        while let Some(row) = self.input.next_row(cancellation)? {
            if evaluate(&self.predicate, &row.values, &self.parameters)?
                == ScalarValue::Boolean(true)
            {
                return Ok(Some(row));
            }
        }
        Ok(None)
    }
}

struct ProjectStream<'a> {
    input: Box<dyn RowStream + 'a>,
    expressions: Vec<(BoundExpression, Option<String>)>,
    parameters: Parameters,
}

struct JoinStream<'a> {
    left: Box<dyn RowStream + 'a>,
    right: Box<dyn RowStream + 'a>,
    kind: JoinKind,
    method: JoinMethod,
    predicate: BoundExpression,
    parameters: Parameters,
    left_width: usize,
    right_width: usize,
    right_rows: Option<Vec<ResultRow>>,
    hash_index: Option<HashMap<JoinKey, Vec<usize>>>,
    matched_right: Vec<bool>,
    current_left: Option<ResultRow>,
    current_hash_key: Option<JoinKey>,
    current_left_matched: bool,
    right_index: usize,
    unmatched_right_index: usize,
    left_exhausted: bool,
    max_memory_bytes: usize,
}

impl RowStream for JoinStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        self.materialize_right(cancellation)?;
        let right_rows = self.right_rows.as_ref().expect("right rows initialized");
        loop {
            if cancellation.is_cancelled() {
                return Err(ExecutionError::Cancelled);
            }
            if self.current_left.is_none() {
                if !self.left_exhausted {
                    self.current_left = self.left.next_row(cancellation)?;
                    self.left_exhausted = self.current_left.is_none();
                }
                self.right_index = 0;
                self.current_left_matched = false;
                if let Some(left) = &self.current_left {
                    if left.values.len() != self.left_width {
                        return Err(ExecutionError::ResultWidthMismatch);
                    }
                    self.current_hash_key = stream_hash_key(self.method, left);
                } else if matches!(self.kind, JoinKind::RightOuter | JoinKind::FullOuter) {
                    while let Some(right) = right_rows.get(self.unmatched_right_index) {
                        let index = self.unmatched_right_index;
                        self.unmatched_right_index += 1;
                        if !self.matched_right[index] {
                            let mut values = vec![ScalarValue::Null; self.left_width];
                            values.extend_from_slice(&right.values);
                            return Ok(Some(ResultRow { values }));
                        }
                    }
                    return Ok(None);
                } else {
                    return Ok(None);
                }
            }
            loop {
                let right_index = stream_right_index(
                    self.method,
                    self.right_index,
                    right_rows.len(),
                    self.current_hash_key.as_ref(),
                    self.hash_index.as_ref(),
                );
                let Some(right_index) = right_index else {
                    break;
                };
                self.right_index += 1;
                let right = &right_rows[right_index];
                let left = self.current_left.as_ref().expect("left row initialized");
                let mut values = Vec::with_capacity(left.values.len() + right.values.len());
                values.extend_from_slice(&left.values);
                values.extend_from_slice(&right.values);
                if evaluate(&self.predicate, &values, &self.parameters)?
                    == ScalarValue::Boolean(true)
                {
                    self.current_left_matched = true;
                    self.matched_right[right_index] = true;
                    match self.kind {
                        JoinKind::Inner
                        | JoinKind::LeftOuter
                        | JoinKind::RightOuter
                        | JoinKind::FullOuter => return Ok(Some(ResultRow { values })),
                        JoinKind::LeftSemi => {
                            let row = self.current_left.take().expect("left row initialized");
                            return Ok(Some(row));
                        }
                        JoinKind::LeftAnti => {
                            self.current_left = None;
                            break;
                        }
                    }
                }
                if cancellation.is_cancelled() {
                    return Err(ExecutionError::Cancelled);
                }
            }
            let matched = self.current_left_matched;
            let left = self.current_left.take();
            match self.kind {
                JoinKind::LeftOuter | JoinKind::FullOuter if !matched => {
                    let mut row = left.expect("left row initialized");
                    row.values
                        .extend(std::iter::repeat(ScalarValue::Null).take(self.right_width));
                    return Ok(Some(row));
                }
                JoinKind::LeftAnti if !matched => {
                    return Ok(left);
                }
                _ => {}
            }
        }
    }
}

fn stream_hash_key(method: JoinMethod, left: &ResultRow) -> Option<JoinKey> {
    match method {
        JoinMethod::NestedLoop => None,
        JoinMethod::Hash { left_ordinal, .. } => {
            left.values.get(left_ordinal as usize).and_then(join_key)
        }
        JoinMethod::Index { .. } => unreachable!("index joins use their own stream"),
    }
}

fn stream_right_index(
    method: JoinMethod,
    cursor: usize,
    right_len: usize,
    key: Option<&JoinKey>,
    hash_index: Option<&HashMap<JoinKey, Vec<usize>>>,
) -> Option<usize> {
    match method {
        JoinMethod::NestedLoop => (cursor < right_len).then_some(cursor),
        JoinMethod::Hash { .. } => key
            .and_then(|key| hash_index?.get(key))
            .and_then(|candidates| candidates.get(cursor))
            .copied(),
        JoinMethod::Index { .. } => unreachable!("index joins use their own stream"),
    }
}

struct IndexJoinStream<'a> {
    left: Box<dyn RowStream + 'a>,
    context: Arc<dyn DirectContext + 'a>,
    kind: JoinKind,
    predicate: BoundExpression,
    parameters: Parameters,
    left_width: usize,
    right_width: usize,
    left_ordinal: u32,
    index_id: coheryn_catalog::ObjectId,
    right_table_id: coheryn_catalog::ObjectId,
    current_left: Option<ResultRow>,
    candidates: Vec<ResultRow>,
    candidate_index: usize,
    current_left_matched: bool,
    max_memory_bytes: usize,
}

impl RowStream for IndexJoinStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        loop {
            if cancellation.is_cancelled() {
                return Err(ExecutionError::Cancelled);
            }
            if self.current_left.is_none() {
                let Some(left) = self.left.next_row(cancellation)? else {
                    return Ok(None);
                };
                if left.values.len() != self.left_width {
                    return Err(ExecutionError::ResultWidthMismatch);
                }
                let rows = self.context.lookup_index(
                    self.index_id,
                    self.right_table_id,
                    &left.values[self.left_ordinal as usize],
                )?;
                let mut retained_bytes = 0_usize;
                self.candidates = rows
                    .into_iter()
                    .map(|row| {
                        if row.values.len() != self.right_width {
                            return Err(ExecutionError::ResultWidthMismatch);
                        }
                        let row = ResultRow { values: row.values };
                        retained_bytes = retained_bytes
                            .checked_add(row_size(&row)?)
                            .ok_or(ExecutionError::ResourceLimitExceeded)?;
                        if retained_bytes > self.max_memory_bytes {
                            return Err(ExecutionError::ResourceLimitExceeded);
                        }
                        Ok(row)
                    })
                    .collect::<Result<_, _>>()?;
                self.current_left = Some(left);
                self.candidate_index = 0;
                self.current_left_matched = false;
            }
            while let Some(right) = self.candidates.get(self.candidate_index) {
                self.candidate_index += 1;
                if cancellation.is_cancelled() {
                    return Err(ExecutionError::Cancelled);
                }
                let left = self.current_left.as_ref().expect("left row initialized");
                let mut values = Vec::with_capacity(self.left_width + self.right_width);
                values.extend_from_slice(&left.values);
                values.extend_from_slice(&right.values);
                if evaluate(&self.predicate, &values, &self.parameters)?
                    == ScalarValue::Boolean(true)
                {
                    self.current_left_matched = true;
                    match self.kind {
                        JoinKind::Inner | JoinKind::LeftOuter => {
                            return Ok(Some(ResultRow { values }));
                        }
                        JoinKind::LeftSemi => {
                            return Ok(self.current_left.take());
                        }
                        JoinKind::LeftAnti => {
                            self.current_left = None;
                            break;
                        }
                        JoinKind::RightOuter | JoinKind::FullOuter => {
                            return Err(ExecutionError::Context(
                                "index join cannot execute right/full outer semantics".into(),
                            ));
                        }
                    }
                }
            }
            let matched = self.current_left_matched;
            let left = self.current_left.take();
            match self.kind {
                JoinKind::LeftOuter if !matched => {
                    let mut row = left.expect("left row initialized");
                    row.values
                        .extend(std::iter::repeat(ScalarValue::Null).take(self.right_width));
                    return Ok(Some(row));
                }
                JoinKind::LeftAnti if !matched => return Ok(left),
                _ => {}
            }
        }
    }
}

impl JoinStream<'_> {
    fn materialize_right(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<(), ExecutionError> {
        if self.right_rows.is_some() {
            return Ok(());
        }
        let mut rows = Vec::new();
        let mut retained_bytes = 0_usize;
        while let Some(row) = self.right.next_row(cancellation)? {
            if row.values.len() != self.right_width {
                return Err(ExecutionError::ResultWidthMismatch);
            }
            retained_bytes = retained_bytes
                .checked_add(row_size(&row)?)
                .and_then(|bytes| bytes.checked_add(1))
                .ok_or(ExecutionError::ResourceLimitExceeded)?;
            if let JoinMethod::Hash { right_ordinal, .. } = self.method {
                if let Some(key) = row.values.get(right_ordinal as usize).and_then(join_key) {
                    retained_bytes = retained_bytes
                        .checked_add(join_key_size(&key))
                        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<usize>()))
                        .ok_or(ExecutionError::ResourceLimitExceeded)?;
                    self.hash_index
                        .as_mut()
                        .expect("hash index initialized")
                        .entry(key)
                        .or_default()
                        .push(rows.len());
                }
            }
            if retained_bytes > self.max_memory_bytes {
                return Err(ExecutionError::ResourceLimitExceeded);
            }
            rows.push(row);
        }
        self.matched_right = vec![false; rows.len()];
        self.right_rows = Some(rows);
        Ok(())
    }
}

impl RowStream for ProjectStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        let Some(row) = self.input.next_row(cancellation)? else {
            return Ok(None);
        };
        Ok(Some(ResultRow {
            values: self
                .expressions
                .iter()
                .map(|(expression, _)| evaluate(expression, &row.values, &self.parameters))
                .collect::<Result<_, _>>()?,
        }))
    }
}

struct DistinctStream<'a> {
    input: Box<dyn RowStream + 'a>,
    seen: Vec<Vec<ScalarValue>>,
    retained_bytes: usize,
    max_memory_bytes: usize,
}

impl RowStream for DistinctStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        while let Some(row) = self.input.next_row(cancellation)? {
            if self.seen.contains(&row.values) {
                continue;
            }
            let retained = self
                .retained_bytes
                .checked_add(row_size(&row)?)
                .ok_or(ExecutionError::ResourceLimitExceeded)?;
            if retained > self.max_memory_bytes {
                return Err(ExecutionError::ResourceLimitExceeded);
            }
            self.retained_bytes = retained;
            self.seen.push(row.values.clone());
            return Ok(Some(row));
        }
        Ok(None)
    }
}

struct LimitStream<'a> {
    input: Box<dyn RowStream + 'a>,
    skip: usize,
    remaining: usize,
}

struct SortStream<'a> {
    input: Box<dyn RowStream + 'a>,
    keys: Vec<crate::BoundOrderKey>,
    rows: Option<std::vec::IntoIter<ResultRow>>,
    max_memory_bytes: usize,
}

struct AggregateStream<'a> {
    input: Box<dyn RowStream + 'a>,
    group_by: Vec<BoundExpression>,
    projection: Vec<(BoundExpression, Option<String>)>,
    parameters: Parameters,
    rows: Option<std::vec::IntoIter<ResultRow>>,
    max_memory_bytes: usize,
}

struct HybridStream<'a> {
    input: PhysicalOperator,
    request: BoundHybridSearch,
    strategy: crate::HybridCandidateStrategy,
    context: Arc<dyn DirectContext + 'a>,
    parameters: Parameters,
    rows: Option<std::vec::IntoIter<ResultRow>>,
    max_memory_bytes: usize,
}

impl RowStream for HybridStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if self.rows.is_none() {
            let rows = execute_hybrid_rows(
                &self.input,
                &self.request,
                self.strategy,
                self.context.as_ref(),
                &self.parameters,
                cancellation,
            )?
            .into_iter()
            .map(|row| ResultRow { values: row.values })
            .collect::<Vec<_>>();
            let retained = rows.iter().try_fold(0_usize, |total, row| {
                total
                    .checked_add(row_size(row)?)
                    .ok_or(ExecutionError::ResourceLimitExceeded)
            })?;
            if retained > self.max_memory_bytes {
                return Err(ExecutionError::ResourceLimitExceeded);
            }
            self.rows = Some(rows.into_iter());
        }
        Ok(self.rows.as_mut().and_then(Iterator::next))
    }
}

impl RowStream for AggregateStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if self.rows.is_none() {
            let mut input_rows = Vec::new();
            let mut retained_bytes = 0_usize;
            while let Some(row) = self.input.next_row(cancellation)? {
                retained_bytes = retained_bytes
                    .checked_add(row_size(&row)?)
                    .ok_or(ExecutionError::ResourceLimitExceeded)?;
                if retained_bytes > self.max_memory_bytes {
                    return Err(ExecutionError::ResourceLimitExceeded);
                }
                input_rows.push(row);
            }
            self.rows = Some(
                aggregate_rows(
                    input_rows,
                    &self.group_by,
                    &self.projection,
                    &self.parameters,
                    cancellation,
                    Some(
                        self.max_memory_bytes
                            .checked_sub(retained_bytes)
                            .ok_or(ExecutionError::ResourceLimitExceeded)?,
                    ),
                )?
                .into_iter(),
            );
        }
        Ok(self.rows.as_mut().and_then(Iterator::next))
    }
}

impl RowStream for SortStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        if self.rows.is_none() {
            let mut rows = Vec::new();
            let mut retained_bytes = 0_usize;
            while let Some(row) = self.input.next_row(cancellation)? {
                validate_sort_row(&row.values, &self.keys)?;
                retained_bytes = retained_bytes
                    .checked_add(row_size(&row)?)
                    .ok_or(ExecutionError::ResourceLimitExceeded)?;
                if retained_bytes > self.max_memory_bytes {
                    return Err(ExecutionError::ResourceLimitExceeded);
                }
                rows.push(row);
            }
            let mut cancelled = false;
            rows.sort_by(|left, right| {
                if cancellation.is_cancelled() {
                    cancelled = true;
                    std::cmp::Ordering::Equal
                } else {
                    compare_sort_rows(&left.values, &right.values, &self.keys)
                }
            });
            if cancelled {
                return Err(ExecutionError::Cancelled);
            }
            self.rows = Some(rows.into_iter());
        }
        Ok(self.rows.as_mut().and_then(Iterator::next))
    }
}

impl RowStream for LimitStream<'_> {
    fn next_row(
        &mut self,
        cancellation: &CancellationToken,
    ) -> Result<Option<ResultRow>, ExecutionError> {
        while self.skip > 0 {
            if self.input.next_row(cancellation)?.is_none() {
                self.skip = 0;
                self.remaining = 0;
                return Ok(None);
            }
            self.skip -= 1;
        }
        if self.remaining == 0 {
            return Ok(None);
        }
        let row = self.input.next_row(cancellation)?;
        if row.is_some() {
            self.remaining -= 1;
        }
        Ok(row)
    }
}

fn build_batch(rows: &[ResultRow], column_count: usize) -> Result<RecordBatch, ExecutionError> {
    let mut columns = (0..column_count)
        .map(|_| ColumnVector {
            values: Vec::with_capacity(rows.len()),
            validity: vec![0; rows.len().div_ceil(64)],
        })
        .collect::<Vec<_>>();
    for (row_index, row) in rows.iter().enumerate() {
        if row.values.len() != column_count {
            return Err(ExecutionError::ResultWidthMismatch);
        }
        for (column, value) in columns.iter_mut().zip(&row.values) {
            if !matches!(value, ScalarValue::Null) {
                column.validity[row_index / 64] |= 1_u64 << (row_index % 64);
            }
            column.values.push(value.clone());
        }
    }
    Ok(RecordBatch {
        columns,
        row_count: rows.len(),
    })
}

pub(crate) fn row_size(row: &ResultRow) -> Result<usize, ExecutionError> {
    row.values.iter().try_fold(0_usize, |total, value| {
        let payload = match value {
            ScalarValue::Null => 0,
            ScalarValue::Boolean(_) => 1,
            ScalarValue::Int64(_) | ScalarValue::UInt64(_) | ScalarValue::Float64(_) => 8,
            ScalarValue::Text(value) => value.len(),
            ScalarValue::Blob(value) => value.len(),
            ScalarValue::Vector(_) => std::mem::size_of::<coheryn_vector::VectorReference>(),
        };
        total
            .checked_add(std::mem::size_of::<ScalarValue>())
            .and_then(|size| size.checked_add(payload))
            .ok_or(ExecutionError::ResourceLimitExceeded)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        bind, execute_direct, lower, parse, physicalize, render_physical_plan,
        BoundColumnDefinition, BoundTargetColumn, CardinalityEstimate, DirectRow, LogicalOperator,
    };
    use coheryn_candidate::{Candidate, CandidateEvidence, CandidateSet};
    use coheryn_catalog::{
        ColumnDescriptor, ColumnId, LogicalType, ObjectKind, OwnedObject, SystemCatalogSnapshot,
        TableDescriptor,
    };
    use coheryn_page::PageId;

    struct CorpusContext {
        table_id: ObjectId,
        rows: Vec<DirectRow>,
    }

    impl DirectContext for CorpusContext {
        fn scan(&self, table_id: ObjectId) -> Result<Vec<DirectRow>, ExecutionError> {
            assert_eq!(table_id, self.table_id);
            Ok(self.rows.clone())
        }

        fn insert(
            &self,
            _table_id: ObjectId,
            _columns: &[BoundTargetColumn],
            _values: &[ScalarValue],
        ) -> Result<DirectRow, ExecutionError> {
            Err(ExecutionError::UnsupportedOperator)
        }

        fn update(
            &self,
            _table_id: ObjectId,
            _row_id: u64,
            _values: &[ScalarValue],
        ) -> Result<(), ExecutionError> {
            Err(ExecutionError::UnsupportedOperator)
        }

        fn delete(&self, _table_id: ObjectId, _row_id: u64) -> Result<(), ExecutionError> {
            Err(ExecutionError::UnsupportedOperator)
        }

        fn create_table(
            &self,
            _name: &str,
            _columns: &[BoundColumnDefinition],
        ) -> Result<(), ExecutionError> {
            Err(ExecutionError::UnsupportedOperator)
        }

        fn drop_table(&self, _name: &str) -> Result<(), ExecutionError> {
            Err(ExecutionError::UnsupportedOperator)
        }
    }

    #[test]
    fn generated_scalar_corpus_matches_direct_execution() {
        let catalog = corpus_catalog();
        let table_id = catalog.tables[0].object_id;
        let context = corpus_context(table_id);
        let cases = [
            ("SELECT * FROM corpus", Parameters::default()),
            (
                "SELECT i + $1, u, f * 2.0, t || '!', b FROM corpus WHERE flag",
                Parameters::new(vec![ScalarValue::Int64(2)]),
            ),
            ("SELECT DISTINCT t FROM corpus", Parameters::default()),
            (
                "SELECT i FROM corpus WHERE nullable IS NULL LIMIT 1 OFFSET 0",
                Parameters::default(),
            ),
        ];
        for (sql, parameters) in cases {
            let plan = lower(&bind(&parse(sql).unwrap(), &catalog).unwrap());
            let cancellation = CancellationToken::default();
            let direct =
                execute_direct(&plan, context.as_ref(), &parameters, &cancellation).unwrap();
            let mut batch = execute_batch(
                &plan,
                &context,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 4096,
                    target_batch_bytes: 96,
                    max_batch_rows: 2,
                },
            )
            .unwrap();
            assert_eq!(
                collect_rows(&mut batch, &cancellation),
                direct.rows,
                "{sql}"
            );
        }
    }

    #[test]
    fn authorized_candidates_match_direct_and_bounded_batch_execution() {
        let catalog = corpus_catalog();
        let table_id = catalog.tables[0].object_id;
        let context = corpus_context(table_id);
        let mut plan = lower(&bind(&parse("SELECT * FROM corpus").unwrap(), &catalog).unwrap());
        let candidates = CandidateSet::new(vec![
            Candidate::new(RowId::new(2).unwrap(), CandidateEvidence::HNSW),
            Candidate::new(RowId::new(1).unwrap(), CandidateEvidence::BTREE),
        ])
        .unwrap()
        .authorize(17, |_| true)
        .unwrap();
        let LogicalOperator::Project { input, .. } = &mut plan.root else {
            panic!("SELECT * must preserve its scan below projection");
        };
        let scan = std::mem::replace(
            input,
            Box::new(LogicalOperator::Values { rows: Vec::new() }),
        );
        *input = Box::new(LogicalOperator::CandidateFilter {
            input: scan,
            candidates,
        });

        let physical = physicalize(&plan);
        assert_eq!(physical.estimated_rows, CardinalityEstimate::Known(2));
        let cancellation = CancellationToken::default();
        let direct = execute_physical_direct(
            &physical,
            context.as_ref(),
            &Parameters::default(),
            &cancellation,
        )
        .unwrap();
        let mut batch = execute_physical_batch(
            &physical,
            &context,
            &Parameters::default(),
            &cancellation,
            ExecutionBudget {
                max_memory_bytes: 4096,
                target_batch_bytes: 64,
                max_batch_rows: 1,
            },
        )
        .unwrap();

        assert_eq!(collect_rows(&mut batch, &cancellation), direct.rows);
        assert_eq!(direct.rows.len(), 2);
        let explanation = render_physical_plan(&physical);
        assert!(explanation.iter().any(|row| {
            row.detail.contains("CandidateFilter method=BinarySearch")
                && row.detail.contains("candidates=2")
                && row.detail.contains("policy_generation=17")
        }));
    }

    #[test]
    fn candidate_filter_fails_closed_without_row_identity() {
        let candidates = CandidateSet::new(vec![Candidate::new(
            RowId::new(1).unwrap(),
            CandidateEvidence::SECURITY_POLICY,
        )])
        .unwrap()
        .authorize(3, |_| true)
        .unwrap();
        let physical = PhysicalPlan {
            catalog_generation: 0,
            dependencies: Vec::new(),
            root: PhysicalOperator::CandidateFilter {
                input: Box::new(PhysicalOperator::Values { rows: vec![vec![]] }),
                evidence: crate::CandidateCostEvidence {
                    candidate_count: 1,
                    policy_generation: 3,
                },
                method: crate::CandidateFilterMethod::BinarySearch,
                candidates,
            },
            output: Vec::new(),
            execution_mode: crate::ExecutionMode::Direct,
            estimated_rows: crate::CardinalityEstimate::Known(1),
            costs: crate::CostComparison {
                direct: crate::CostEstimate::Unknown,
                batch: crate::CostEstimate::Unknown,
            },
            normalization: crate::NormalizationReport::default(),
        };
        let catalog = corpus_catalog();
        let context = corpus_context(catalog.tables[0].object_id);
        assert_eq!(
            execute_physical_direct(
                &physical,
                context.as_ref(),
                &Parameters::default(),
                &CancellationToken::default(),
            ),
            Err(ExecutionError::MissingRowIdentity)
        );
    }

    #[test]
    fn cancellation_between_pulls_stops_the_pipeline() {
        let catalog = corpus_catalog();
        let context = corpus_context(catalog.tables[0].object_id);
        let plan = lower(&bind(&parse("SELECT * FROM corpus").unwrap(), &catalog).unwrap());
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let mut result = execute_batch(
            &plan,
            &context,
            &parameters,
            &cancellation,
            ExecutionBudget {
                max_memory_bytes: 4096,
                target_batch_bytes: 4096,
                max_batch_rows: 1,
            },
        )
        .unwrap();
        assert_eq!(
            result.next_batch(&cancellation).unwrap().unwrap().row_count,
            1
        );
        cancellation.cancel();
        assert!(matches!(
            result.next_batch(&cancellation),
            Err(ExecutionError::Cancelled)
        ));
    }

    #[test]
    fn wide_row_budget_accepts_exact_size_and_rejects_one_byte_less() {
        let catalog = corpus_catalog();
        let context = corpus_context(catalog.tables[0].object_id);
        let plan = lower(&bind(&parse("SELECT $1").unwrap(), &catalog).unwrap());
        let parameters = Parameters::new(vec![ScalarValue::Text("x".repeat(256))]);
        let expected = ResultRow {
            values: vec![ScalarValue::Text("x".repeat(256))],
        };
        let exact = row_size(&expected).unwrap();
        let cancellation = CancellationToken::default();
        let mut accepted = execute_batch(
            &plan,
            &context,
            &parameters,
            &cancellation,
            ExecutionBudget {
                max_memory_bytes: exact,
                target_batch_bytes: exact,
                max_batch_rows: 1,
            },
        )
        .unwrap();
        assert_eq!(collect_rows(&mut accepted, &cancellation), vec![expected]);

        let mut rejected = execute_batch(
            &plan,
            &context,
            &parameters,
            &cancellation,
            ExecutionBudget {
                max_memory_bytes: exact - 1,
                target_batch_bytes: exact - 1,
                max_batch_rows: 1,
            },
        )
        .unwrap();
        assert!(matches!(
            rejected.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
    }

    fn corpus_context(table_id: ObjectId) -> Arc<dyn DirectContext> {
        Arc::new(CorpusContext {
            table_id,
            rows: corpus_rows(),
        })
    }

    fn collect_rows(
        result: &mut BatchResult<'_>,
        cancellation: &CancellationToken,
    ) -> Vec<ResultRow> {
        let mut rows = Vec::new();
        while let Some(batch) = result.next_batch(cancellation).unwrap() {
            for row_index in 0..batch.row_count {
                rows.push(ResultRow {
                    values: batch
                        .columns
                        .iter()
                        .map(|column| column.value(row_index).unwrap().clone())
                        .collect(),
                });
            }
        }
        rows
    }

    fn corpus_rows() -> Vec<DirectRow> {
        vec![
            DirectRow {
                row_id: 1,
                values: vec![
                    ScalarValue::Boolean(true),
                    ScalarValue::Int64(-2),
                    ScalarValue::UInt64(2),
                    ScalarValue::Float64(1.5),
                    ScalarValue::Text("alpha".into()),
                    ScalarValue::Blob(vec![0, 1]),
                    ScalarValue::Null,
                ],
            },
            DirectRow {
                row_id: 2,
                values: vec![
                    ScalarValue::Boolean(false),
                    ScalarValue::Int64(4),
                    ScalarValue::UInt64(8),
                    ScalarValue::Float64(-0.5),
                    ScalarValue::Text("alpha".into()),
                    ScalarValue::Blob(vec![2, 3]),
                    ScalarValue::Text("present".into()),
                ],
            },
        ]
    }

    fn corpus_catalog() -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        let definitions = [
            ("flag", LogicalType::Boolean, false),
            ("i", LogicalType::Int64, false),
            ("u", LogicalType::UInt64, false),
            ("f", LogicalType::Float64, false),
            ("t", LogicalType::Text, false),
            ("b", LogicalType::Blob, false),
            ("nullable", LogicalType::Text, true),
        ];
        let columns = definitions
            .into_iter()
            .enumerate()
            .map(
                |(ordinal, (name, logical_type, nullable))| ColumnDescriptor {
                    column_id: ColumnId::new(u64::try_from(ordinal).unwrap() + 1).unwrap(),
                    ordinal: u32::try_from(ordinal).unwrap(),
                    name: name.into(),
                    logical_type,
                    nullable,
                },
            )
            .collect();
        SystemCatalogSnapshot {
            generation: 1,
            next_object_id: 2,
            next_column_id: 8,
            objects: vec![OwnedObject {
                object_id: table_id,
                kind: ObjectKind::Table,
                root: PageId(20),
                pages: vec![PageId(20)],
            }],
            tables: vec![TableDescriptor {
                object_id: table_id,
                schema_version: 1,
                name: "corpus".into(),
                row_directory_root: PageId(20),
                columns,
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
