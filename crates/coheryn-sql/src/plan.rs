use crate::binder::{contains_aggregate, same_bound_expression};
use crate::{
    BoundAssignment, BoundColumnDefinition, BoundExpression, BoundExpressionKind,
    BoundHybridSearch, BoundOrderKey, BoundSelect, BoundStatement, BoundStatementKind,
    BoundTargetColumn, BoundType, SchemaDependency,
};
use coheryn_candidate::AuthorizedCandidateSet;
use coheryn_catalog::{LogicalType, ObjectId, SystemCatalogSnapshot};
use coheryn_types::RowId;

/// Storage-independent typed logical plan.
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalPlan {
    /// Catalog generation observed by the binder.
    pub catalog_generation: u64,
    /// Referenced object schema versions.
    pub dependencies: Vec<SchemaDependency>,
    /// Root logical operator.
    pub root: LogicalOperator,
    /// Ordered statement result schema. DDL without rows has an empty schema.
    pub output: Vec<LogicalOutput>,
}

impl LogicalPlan {
    /// Returns whether all referenced objects retain their required schema versions.
    pub fn is_compatible_with(&self, catalog: &SystemCatalogSnapshot) -> bool {
        self.dependencies.iter().all(|dependency| {
            catalog.tables.iter().any(|table| {
                table.object_id == dependency.object_id
                    && table.schema_version == dependency.schema_version
            })
        })
    }
}

/// Ordered logical result column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LogicalOutput {
    /// Explicit authored alias, when supplied.
    pub name: Option<String>,
    /// Typed output contract.
    pub data_type: BoundType,
}

/// Initial relational logical algebra.
#[derive(Clone, Debug, PartialEq)]
pub enum LogicalOperator {
    /// One stable catalog table scan.
    TableScan {
        /// Stable table identity.
        table_id: ObjectId,
    },
    /// Constant tuples; one empty tuple represents `SELECT` without `FROM`.
    Values {
        /// Typed constant/parameter expression rows.
        rows: Vec<Vec<BoundExpression>>,
    },
    /// Three-valued row predicate.
    Filter {
        /// Input relation.
        input: Box<Self>,
        /// Bound Boolean predicate.
        predicate: BoundExpression,
    },
    /// Authorization-certified row-identity restriction.
    ///
    /// This operator must remain below identity-destroying projection, join,
    /// aggregation, and set operators.
    CandidateFilter {
        /// Identity-preserving input relation.
        input: Box<Self>,
        /// Canonical candidates already accepted by one policy generation.
        candidates: AuthorizedCandidateSet<RowId>,
    },
    /// Authorization-gated native text/vector retrieval and rank fusion.
    HybridSearch {
        /// Identity-preserving filtered table input.
        input: Box<Self>,
        /// Stable catalog identities and bounded query configuration.
        request: BoundHybridSearch,
    },
    /// Inner join; only predicate TRUE emits a concatenated row.
    Join {
        /// Requested relational semantics.
        kind: crate::JoinKind,
        /// Left input, which may itself be a join.
        left: Box<Self>,
        /// Right table or relation input.
        right: Box<Self>,
        /// Boolean match predicate over the concatenated row.
        predicate: BoundExpression,
        /// Left input width.
        left_width: u32,
        /// Right input width.
        right_width: u32,
    },
    /// Ordered expression projection.
    Project {
        /// Input relation.
        input: Box<Self>,
        /// Typed expressions and aliases.
        expressions: Vec<(BoundExpression, Option<String>)>,
    },
    /// Duplicate elimination.
    Distinct {
        /// Input relation.
        input: Box<Self>,
    },
    /// Scalar or grouped aggregate evaluation.
    Aggregate {
        /// Filtered source rows.
        input: Box<Self>,
        /// Grouping expressions in authored order.
        group_by: Vec<BoundExpression>,
        /// Group/aggregate result expressions.
        projection: Vec<(BoundExpression, Option<String>)>,
    },
    /// Stable ordering over projected result ordinals.
    Sort {
        /// Input operator.
        input: Box<Self>,
        /// Lexicographic ordering keys.
        keys: Vec<BoundOrderKey>,
    },
    /// Result bound and/or offset.
    Limit {
        /// Input relation.
        input: Box<Self>,
        /// Optional row count.
        limit: Option<BoundExpression>,
        /// Optional skipped row count.
        offset: Option<BoundExpression>,
    },
    /// Row insertion from constant value tuples.
    Insert {
        /// Stable target table.
        table_id: ObjectId,
        /// Target columns matching each input tuple.
        columns: Vec<BoundTargetColumn>,
        /// Values-producing input.
        input: Box<Self>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Single-table update.
    Update {
        /// Stable target table.
        table_id: ObjectId,
        /// Filtered target input.
        input: Box<Self>,
        /// Typed assignments.
        assignments: Vec<BoundAssignment>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Single-table deletion.
    Delete {
        /// Stable target table.
        table_id: ObjectId,
        /// Filtered target input.
        input: Box<Self>,
        /// Affected-row projection.
        returning: Vec<(BoundExpression, Option<String>)>,
    },
    /// Catalog table creation.
    CreateTable {
        /// Suppress duplicate-table failure.
        if_not_exists: bool,
        /// Whether binding observed an existing table.
        already_exists: bool,
        /// Authored table name.
        name: String,
        /// Validated columns.
        columns: Vec<BoundColumnDefinition>,
    },
    /// Catalog secondary-index creation.
    CreateIndex {
        /// Suppress duplicate-index failure.
        if_not_exists: bool,
        /// Whether binding observed an existing index.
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
        /// Suppress missing-table failure.
        if_exists: bool,
        /// Resolved identity, absent only for an `IF EXISTS` no-op.
        table_id: Option<ObjectId>,
        /// Authored table name.
        name: String,
    },
    /// Catalog secondary-index removal.
    DropIndex {
        /// Suppress missing-index failure.
        if_exists: bool,
        /// Resolved index identity.
        index_id: Option<ObjectId>,
        /// Authored index name.
        name: String,
    },
    /// Explicit transaction-control operation.
    TransactionControl(TransactionAction),
    /// Governed database administration operation.
    Administration(AdministrationCommand),
    /// Inspect or execute-and-measure one wrapped logical plan.
    Explain {
        /// Whether the wrapped plan executes.
        analyze: bool,
        /// Fully bound wrapped plan.
        plan: Box<LogicalPlan>,
    },
}

/// Typed administration command executed outside user transactions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AdministrationCommand {
    /// Publish a clean checkpoint without recycling WAL.
    Checkpoint,
    /// Run bounded logical and physical vacuum.
    Vacuum,
    /// Collect and durably publish planner statistics.
    Analyze,
    /// Rebuild one stable index identity.
    Reindex {
        /// Bound index identity.
        index_id: ObjectId,
        /// Catalog name used for runtime identity revalidation.
        name: String,
    },
    /// Perform non-mutating deep integrity validation.
    IntegrityCheck,
}

/// Logical transaction-control action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransactionAction {
    /// Begin a transaction.
    Begin,
    /// Commit the active transaction.
    Commit,
    /// Roll back the active transaction.
    Rollback,
}

/// Lowers one typed bound statement into the initial logical algebra.
pub fn lower(statement: &BoundStatement) -> LogicalPlan {
    let (root, output) = match &statement.kind {
        BoundStatementKind::Select(select) => lower_select(select),
        BoundStatementKind::CreateTable(create) => (
            LogicalOperator::CreateTable {
                if_not_exists: create.if_not_exists,
                already_exists: create.already_exists,
                name: create.name.clone(),
                columns: create.columns.clone(),
            },
            Vec::new(),
        ),
        BoundStatementKind::CreateIndex(create) => (
            LogicalOperator::CreateIndex {
                if_not_exists: create.if_not_exists,
                already_exists: create.already_exists,
                unique: create.unique,
                name: create.name.clone(),
                table_id: create.table_id,
                table_name: create.table_name.clone(),
                column_id: create.column_id,
                column_name: create.column_name.clone(),
            },
            Vec::new(),
        ),
        BoundStatementKind::DropTable(drop) => (
            LogicalOperator::DropTable {
                if_exists: drop.if_exists,
                table_id: drop.table_id,
                name: drop.name.clone(),
            },
            Vec::new(),
        ),
        BoundStatementKind::DropIndex(drop) => (
            LogicalOperator::DropIndex {
                if_exists: drop.if_exists,
                index_id: drop.index_id,
                name: drop.name.clone(),
            },
            Vec::new(),
        ),
        BoundStatementKind::Insert(insert) => (
            LogicalOperator::Insert {
                table_id: insert.table_id,
                columns: insert.columns.clone(),
                input: Box::new(LogicalOperator::Values {
                    rows: insert.rows.clone(),
                }),
                returning: insert.returning.clone(),
            },
            expression_output(&insert.returning),
        ),
        BoundStatementKind::Update(update) => (
            LogicalOperator::Update {
                table_id: update.table_id,
                input: Box::new(filtered_relation(update.table_id, update.filter.as_ref())),
                assignments: update.assignments.clone(),
                returning: update.returning.clone(),
            },
            expression_output(&update.returning),
        ),
        BoundStatementKind::Delete(delete) => (
            LogicalOperator::Delete {
                table_id: delete.table_id,
                input: Box::new(filtered_relation(delete.table_id, delete.filter.as_ref())),
                returning: delete.returning.clone(),
            },
            expression_output(&delete.returning),
        ),
        BoundStatementKind::Begin => transaction(TransactionAction::Begin),
        BoundStatementKind::Commit => transaction(TransactionAction::Commit),
        BoundStatementKind::Rollback => transaction(TransactionAction::Rollback),
        BoundStatementKind::Checkpoint => administration(AdministrationCommand::Checkpoint),
        BoundStatementKind::Vacuum => administration(AdministrationCommand::Vacuum),
        BoundStatementKind::Analyze => administration(AdministrationCommand::Analyze),
        BoundStatementKind::Reindex(reindex) => administration(AdministrationCommand::Reindex {
            index_id: reindex.index_id,
            name: reindex.name.clone(),
        }),
        BoundStatementKind::IntegrityCheck => administration(AdministrationCommand::IntegrityCheck),
        BoundStatementKind::Explain(explain) => (
            LogicalOperator::Explain {
                analyze: explain.analyze,
                plan: Box::new(lower(&explain.statement)),
            },
            explain_output(),
        ),
    };
    LogicalPlan {
        catalog_generation: statement.catalog_generation,
        dependencies: statement.dependencies.clone(),
        root,
        output,
    }
}

fn lower_select(select: &BoundSelect) -> (LogicalOperator, Vec<LogicalOutput>) {
    let mut input = select
        .table_ids
        .first()
        .map_or_else(|| relation(None), |table_id| relation(Some(*table_id)));
    for join in &select.joins {
        input = LogicalOperator::Join {
            kind: join.kind,
            left: Box::new(input),
            right: Box::new(LogicalOperator::TableScan {
                table_id: join.table_id,
            }),
            predicate: join.predicate.clone(),
            left_width: join.left_width,
            right_width: join.right_width,
        };
    }
    if let Some(predicate) = &select.filter {
        input = LogicalOperator::Filter {
            input: Box::new(input),
            predicate: predicate.clone(),
        };
    }
    if let Some(request) = &select.hybrid_search {
        input = LogicalOperator::HybridSearch {
            input: Box::new(input),
            request: request.clone(),
        };
    }
    let aggregate_query = !select.group_by.is_empty()
        || select.having.is_some()
        || select
            .projection
            .iter()
            .any(|(expression, _)| contains_aggregate(expression));
    input = if aggregate_query {
        let aggregate = lower_aggregate(select, input);
        let mut aggregate_input = LogicalOperator::Aggregate {
            input: Box::new(aggregate.input),
            group_by: select.group_by.clone(),
            projection: aggregate.outputs,
        };
        if let Some(having) = aggregate.having {
            aggregate_input = LogicalOperator::Filter {
                input: Box::new(aggregate_input),
                predicate: having,
            };
        }
        LogicalOperator::Project {
            input: Box::new(aggregate_input),
            expressions: aggregate.projection,
        }
    } else {
        LogicalOperator::Project {
            input: Box::new(input),
            expressions: select.projection.clone(),
        }
    };
    if select.distinct {
        input = LogicalOperator::Distinct {
            input: Box::new(input),
        };
    }
    if !select.order_by.is_empty() {
        input = LogicalOperator::Sort {
            input: Box::new(input),
            keys: select.order_by.clone(),
        };
    }
    if select.hybrid_search.is_none() && (select.limit.is_some() || select.offset.is_some()) {
        input = LogicalOperator::Limit {
            input: Box::new(input),
            limit: select.limit.clone(),
            offset: select.offset.clone(),
        };
    }
    (input, expression_output(&select.projection))
}

struct AggregateLowering {
    input: LogicalOperator,
    outputs: Vec<(BoundExpression, Option<String>)>,
    projection: Vec<(BoundExpression, Option<String>)>,
    having: Option<BoundExpression>,
}

fn lower_aggregate(select: &BoundSelect, input: LogicalOperator) -> AggregateLowering {
    let mut output_expressions = select.group_by.clone();
    for (expression, _) in &select.projection {
        collect_aggregate_outputs(expression, &mut output_expressions);
    }
    if let Some(having) = &select.having {
        collect_aggregate_outputs(having, &mut output_expressions);
    }
    let projection = select
        .projection
        .iter()
        .map(|(expression, alias)| {
            (
                rewrite_aggregate_expression(expression, &output_expressions),
                alias.clone(),
            )
        })
        .collect();
    let having = select
        .having
        .as_ref()
        .map(|expression| rewrite_aggregate_expression(expression, &output_expressions));
    AggregateLowering {
        input,
        outputs: output_expressions
            .into_iter()
            .map(|expression| (expression, None))
            .collect(),
        projection,
        having,
    }
}

fn collect_aggregate_outputs(expression: &BoundExpression, outputs: &mut Vec<BoundExpression>) {
    if matches!(expression.kind, BoundExpressionKind::Aggregate { .. }) {
        if !outputs
            .iter()
            .any(|output| same_bound_expression(output, expression))
        {
            outputs.push(expression.clone());
        }
        return;
    }
    match &expression.kind {
        BoundExpressionKind::Unary { expression, .. }
        | BoundExpressionKind::IsNull { expression, .. }
        | BoundExpressionKind::Cast { expression, .. } => {
            collect_aggregate_outputs(expression, outputs);
        }
        BoundExpressionKind::Binary { left, right, .. } => {
            collect_aggregate_outputs(left, outputs);
            collect_aggregate_outputs(right, outputs);
        }
        BoundExpressionKind::ScalarFunction { arguments, .. } => {
            for argument in arguments {
                collect_aggregate_outputs(argument, outputs);
            }
        }
        BoundExpressionKind::Literal(_)
        | BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::Column { .. }
        | BoundExpressionKind::AggregateOutput { .. }
        | BoundExpressionKind::Aggregate { .. } => {}
    }
}

fn rewrite_aggregate_expression(
    expression: &BoundExpression,
    outputs: &[BoundExpression],
) -> BoundExpression {
    if let Some(ordinal) = outputs
        .iter()
        .position(|output| same_bound_expression(output, expression))
    {
        return BoundExpression {
            kind: BoundExpressionKind::AggregateOutput { ordinal },
            data_type: expression.data_type,
            span: expression.span,
        };
    }
    let mut rewritten = expression.clone();
    rewritten.kind = match &expression.kind {
        BoundExpressionKind::Unary {
            operator,
            expression,
        } => BoundExpressionKind::Unary {
            operator: *operator,
            expression: Box::new(rewrite_aggregate_expression(expression, outputs)),
        },
        BoundExpressionKind::Binary {
            left,
            operator,
            right,
        } => BoundExpressionKind::Binary {
            left: Box::new(rewrite_aggregate_expression(left, outputs)),
            operator: *operator,
            right: Box::new(rewrite_aggregate_expression(right, outputs)),
        },
        BoundExpressionKind::IsNull {
            expression,
            negated,
        } => BoundExpressionKind::IsNull {
            expression: Box::new(rewrite_aggregate_expression(expression, outputs)),
            negated: *negated,
        },
        BoundExpressionKind::Cast { expression, target } => BoundExpressionKind::Cast {
            expression: Box::new(rewrite_aggregate_expression(expression, outputs)),
            target: *target,
        },
        BoundExpressionKind::ScalarFunction {
            function,
            arguments,
        } => BoundExpressionKind::ScalarFunction {
            function: *function,
            arguments: arguments
                .iter()
                .map(|argument| rewrite_aggregate_expression(argument, outputs))
                .collect(),
        },
        _ => expression.kind.clone(),
    };
    rewritten
}

fn relation(table_id: Option<ObjectId>) -> LogicalOperator {
    table_id.map_or_else(
        || LogicalOperator::Values {
            rows: vec![Vec::new()],
        },
        |table_id| LogicalOperator::TableScan { table_id },
    )
}

fn filtered_relation(table_id: ObjectId, filter: Option<&BoundExpression>) -> LogicalOperator {
    let input = LogicalOperator::TableScan { table_id };
    filter.map_or(input.clone(), |predicate| LogicalOperator::Filter {
        input: Box::new(input),
        predicate: predicate.clone(),
    })
}

fn expression_output(expressions: &[(BoundExpression, Option<String>)]) -> Vec<LogicalOutput> {
    expressions
        .iter()
        .map(|(expression, name)| LogicalOutput {
            name: name.clone(),
            data_type: expression.data_type,
        })
        .collect()
}

fn transaction(action: TransactionAction) -> (LogicalOperator, Vec<LogicalOutput>) {
    (LogicalOperator::TransactionControl(action), Vec::new())
}

fn administration(command: AdministrationCommand) -> (LogicalOperator, Vec<LogicalOutput>) {
    (LogicalOperator::Administration(command), Vec::new())
}

fn explain_output() -> Vec<LogicalOutput> {
    ["section", "detail"]
        .into_iter()
        .map(|name| LogicalOutput {
            name: Some(name.to_owned()),
            data_type: BoundType {
                logical_type: Some(LogicalType::Text),
                nullable: false,
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bind, parse};
    use coheryn_catalog::{
        ColumnDescriptor, ColumnId, LogicalType, ObjectKind, OwnedObject, TableDescriptor,
    };
    use coheryn_page::PageId;

    fn catalog() -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        SystemCatalogSnapshot {
            generation: 3,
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
                schema_version: 2,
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

    #[test]
    fn lowers_select_in_semantic_operator_order() {
        let catalog = catalog();
        let bound = bind(
            &parse("SELECT DISTINCT id + 1 AS next FROM events WHERE id > 0 LIMIT 5").unwrap(),
            &catalog,
        )
        .unwrap();
        let plan = lower(&bound);
        assert!(plan.is_compatible_with(&catalog));
        assert_eq!(plan.output[0].name.as_deref(), Some("next"));
        let LogicalOperator::Limit { input, .. } = plan.root else {
            panic!("expected limit")
        };
        let LogicalOperator::Distinct { input } = *input else {
            panic!("expected distinct")
        };
        let LogicalOperator::Project { input, .. } = *input else {
            panic!("expected project")
        };
        assert!(matches!(*input, LogicalOperator::Filter { .. }));
    }

    #[test]
    fn lowers_having_between_deduplicated_aggregate_state_and_projection() {
        let catalog = catalog();
        let plan = lower(
            &bind(
                &parse("SELECT SUM(id) + 1 FROM events HAVING SUM(id) > 0").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let LogicalOperator::Project { input, expressions } = plan.root else {
            panic!("expected final projection");
        };
        assert!(matches!(
            expressions[0].0.kind,
            BoundExpressionKind::Binary { .. }
        ));
        let LogicalOperator::Filter { input, predicate } = *input else {
            panic!("expected HAVING filter");
        };
        assert!(matches!(predicate.kind, BoundExpressionKind::Binary { .. }));
        let LogicalOperator::Aggregate { projection, .. } = *input else {
            panic!("expected aggregate");
        };
        assert_eq!(projection.len(), 1, "SUM state must be shared");
        assert!(matches!(
            projection[0].0.kind,
            BoundExpressionKind::Aggregate { .. }
        ));
    }

    #[test]
    fn lowers_insert_values_and_transaction_control() {
        let catalog = catalog();
        let bound = bind(
            &parse("INSERT INTO events VALUES (1), (2) RETURNING id").unwrap(),
            &catalog,
        )
        .unwrap();
        let plan = lower(&bound);
        assert_eq!(plan.output.len(), 1);
        let LogicalOperator::Insert { input, .. } = plan.root else {
            panic!("expected insert")
        };
        let LogicalOperator::Values { rows } = *input else {
            panic!("expected values")
        };
        assert_eq!(rows.len(), 2);

        let control = lower(&bind(&parse("BEGIN").unwrap(), &catalog).unwrap());
        assert_eq!(
            control.root,
            LogicalOperator::TransactionControl(TransactionAction::Begin)
        );
        let administration = lower(&bind(&parse("CHECKPOINT").unwrap(), &catalog).unwrap());
        assert_eq!(
            administration.root,
            LogicalOperator::Administration(AdministrationCommand::Checkpoint)
        );
    }
}
