use crate::executor::evaluate;
use crate::{
    scalar_function_metadata, BinaryOperator, BoundExpression, BoundExpressionKind,
    FunctionVolatility, Literal, LogicalOperator, LogicalPlan, Parameters, ScalarValue,
    UnaryOperator,
};
use coheryn_catalog::LogicalType;

/// Deterministic accounting for applied normalization rules.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NormalizationReport {
    /// Fully constant expression trees replaced by literals.
    pub expressions_folded: u64,
    /// Constant-true filters removed.
    pub filters_removed: u64,
    /// Constant-false/NULL filters replaced by empty relations.
    pub empty_relations: u64,
    /// Adjacent proven-total filters combined without changing error timing.
    pub filters_merged: u64,
    /// Exact identity projections removed while preserving output contracts.
    pub projections_removed: u64,
}

/// Normalized logical plan and its deterministic rewrite report.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizedPlan {
    /// Rewritten logical plan.
    pub plan: LogicalPlan,
    /// Counts of applied rule families.
    pub report: NormalizationReport,
}

/// Applies semantics-preserving logical normalization and constant folding.
///
/// Folding is limited to complete constant subtrees that evaluate successfully.
/// Runtime errors, parameters, column references, and evaluation order are
/// therefore preserved rather than speculatively simplified.
pub fn normalize(plan: &LogicalPlan) -> NormalizedPlan {
    let mut report = NormalizationReport::default();
    let root = normalize_operator(&plan.root, &mut report);
    NormalizedPlan {
        plan: LogicalPlan {
            catalog_generation: plan.catalog_generation,
            dependencies: plan.dependencies.clone(),
            root,
            output: plan.output.clone(),
        },
        report,
    }
}

#[allow(clippy::too_many_lines)] // Central exhaustive normalization prevents silent node omission.
fn normalize_operator(
    operator: &LogicalOperator,
    report: &mut NormalizationReport,
) -> LogicalOperator {
    match operator {
        LogicalOperator::TableScan { .. }
        | LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_)
        | LogicalOperator::Explain { .. } => operator.clone(),
        LogicalOperator::Values { rows } => LogicalOperator::Values {
            rows: rows
                .iter()
                .map(|row| normalize_expressions(row, report))
                .collect(),
        },
        LogicalOperator::Filter { input, predicate } => normalize_filter(input, predicate, report),
        LogicalOperator::CandidateFilter { input, candidates } => {
            normalize_candidate_filter(input, candidates, report)
        }
        LogicalOperator::HybridSearch { input, request } => {
            normalize_hybrid(input, request, report)
        }
        LogicalOperator::Join {
            kind,
            left,
            right,
            predicate,
            left_width,
            right_width,
        } => LogicalOperator::Join {
            kind: *kind,
            left: Box::new(normalize_operator(left, report)),
            right: Box::new(normalize_operator(right, report)),
            predicate: normalize_expression(predicate, report),
            left_width: *left_width,
            right_width: *right_width,
        },
        LogicalOperator::Project { input, expressions } => {
            normalize_project(input, expressions, report)
        }
        LogicalOperator::Distinct { input } => LogicalOperator::Distinct {
            input: Box::new(normalize_operator(input, report)),
        },
        LogicalOperator::Aggregate {
            input,
            group_by,
            projection,
        } => LogicalOperator::Aggregate {
            input: Box::new(normalize_operator(input, report)),
            group_by: normalize_expressions(group_by, report),
            projection: normalize_named_expressions(projection, report),
        },
        LogicalOperator::Sort { input, keys } => LogicalOperator::Sort {
            input: Box::new(normalize_operator(input, report)),
            keys: keys.clone(),
        },
        LogicalOperator::Limit {
            input,
            limit,
            offset,
        } => LogicalOperator::Limit {
            input: Box::new(normalize_operator(input, report)),
            limit: limit
                .as_ref()
                .map(|expression| normalize_expression(expression, report)),
            offset: offset
                .as_ref()
                .map(|expression| normalize_expression(expression, report)),
        },
        LogicalOperator::Insert {
            table_id,
            columns,
            input,
            returning,
        } => LogicalOperator::Insert {
            table_id: *table_id,
            columns: columns.clone(),
            input: Box::new(normalize_operator(input, report)),
            returning: normalize_named_expressions(returning, report),
        },
        LogicalOperator::Update {
            table_id,
            input,
            assignments,
            returning,
        } => LogicalOperator::Update {
            table_id: *table_id,
            input: Box::new(normalize_operator(input, report)),
            assignments: assignments
                .iter()
                .map(|assignment| crate::BoundAssignment {
                    target: assignment.target.clone(),
                    value: normalize_expression(&assignment.value, report),
                })
                .collect(),
            returning: normalize_named_expressions(returning, report),
        },
        LogicalOperator::Delete {
            table_id,
            input,
            returning,
        } => normalize_delete(*table_id, input, returning, report),
    }
}

fn normalize_candidate_filter(
    input: &LogicalOperator,
    candidates: &coheryn_candidate::AuthorizedCandidateSet<coheryn_types::RowId>,
    report: &mut NormalizationReport,
) -> LogicalOperator {
    LogicalOperator::CandidateFilter {
        input: Box::new(normalize_operator(input, report)),
        candidates: candidates.clone(),
    }
}

fn normalize_hybrid(
    input: &LogicalOperator,
    request: &crate::BoundHybridSearch,
    report: &mut NormalizationReport,
) -> LogicalOperator {
    LogicalOperator::HybridSearch {
        input: Box::new(normalize_operator(input, report)),
        request: request.clone(),
    }
}

fn normalize_delete(
    table_id: coheryn_catalog::ObjectId,
    input: &LogicalOperator,
    returning: &[(BoundExpression, Option<String>)],
    report: &mut NormalizationReport,
) -> LogicalOperator {
    LogicalOperator::Delete {
        table_id,
        input: Box::new(normalize_operator(input, report)),
        returning: normalize_named_expressions(returning, report),
    }
}

fn normalize_filter(
    input: &LogicalOperator,
    predicate: &BoundExpression,
    report: &mut NormalizationReport,
) -> LogicalOperator {
    let input = normalize_operator(input, report);
    let predicate = normalize_expression(predicate, report);
    match predicate.kind {
        BoundExpressionKind::Literal(Literal::Boolean(true)) => {
            report.filters_removed += 1;
            input
        }
        BoundExpressionKind::Literal(Literal::Boolean(false) | Literal::Null) => {
            if can_replace_with_empty(&input) {
                report.empty_relations += 1;
                LogicalOperator::Values { rows: Vec::new() }
            } else {
                LogicalOperator::Filter {
                    input: Box::new(input),
                    predicate,
                }
            }
        }
        _ => merge_total_filters(input, predicate, report),
    }
}

fn normalize_project(
    input: &LogicalOperator,
    expressions: &[(BoundExpression, Option<String>)],
    report: &mut NormalizationReport,
) -> LogicalOperator {
    let input = normalize_operator(input, report);
    let expressions = normalize_named_expressions(expressions, report);
    if let LogicalOperator::Project {
        expressions: inner_expressions,
        ..
    } = &input
    {
        if is_identity_projection(&expressions, inner_expressions) {
            report.projections_removed += 1;
            return input;
        }
    }
    LogicalOperator::Project {
        input: Box::new(input),
        expressions,
    }
}

fn can_replace_with_empty(input: &LogicalOperator) -> bool {
    match input {
        LogicalOperator::TableScan { .. } => true,
        LogicalOperator::Values { rows } => rows
            .iter()
            .flatten()
            .all(|expression| matches!(expression.kind, BoundExpressionKind::Literal(_))),
        _ => false,
    }
}

fn merge_total_filters(
    input: LogicalOperator,
    outer: BoundExpression,
    report: &mut NormalizationReport,
) -> LogicalOperator {
    let LogicalOperator::Filter {
        input: inner_input,
        predicate: inner,
    } = input
    else {
        return LogicalOperator::Filter {
            input: Box::new(input),
            predicate: outer,
        };
    };
    if !is_proven_total(&inner) || !is_proven_total(&outer) {
        return LogicalOperator::Filter {
            input: Box::new(LogicalOperator::Filter {
                input: inner_input,
                predicate: inner,
            }),
            predicate: outer,
        };
    }
    report.filters_merged += 1;
    let span = inner.span.cover(outer.span);
    let data_type = crate::BoundType {
        logical_type: outer.data_type.logical_type,
        nullable: inner.data_type.nullable || outer.data_type.nullable,
    };
    LogicalOperator::Filter {
        input: inner_input,
        predicate: BoundExpression {
            kind: BoundExpressionKind::Binary {
                left: Box::new(inner),
                operator: BinaryOperator::And,
                right: Box::new(outer),
            },
            data_type,
            span,
        },
    }
}

fn is_identity_projection(
    outer: &[(BoundExpression, Option<String>)],
    inner: &[(BoundExpression, Option<String>)],
) -> bool {
    outer.len() == inner.len()
        && outer.iter().zip(inner).enumerate().all(
            |(ordinal, ((expression, _), (inner_expression, _)))| {
                expression.data_type == inner_expression.data_type
                    && matches!(
                        (&expression.kind, &inner_expression.kind),
                        (
                            BoundExpressionKind::Column {
                                table_id,
                                column_id,
                                ordinal: column_ordinal,
                            },
                            BoundExpressionKind::Column {
                                table_id: inner_table_id,
                                column_id: inner_column_id,
                                ordinal: inner_ordinal,
                            }
                        ) if table_id == inner_table_id
                            && column_id == inner_column_id
                            && column_ordinal == inner_ordinal
                            && usize::try_from(*column_ordinal) == Ok(ordinal)
                    )
            },
        )
}

/// The current expression enum contains no volatile functions. Keeping this
/// guard explicit makes future variants fail closed until volatility metadata
/// and error behavior are classified deliberately.
fn is_proven_total(expression: &BoundExpression) -> bool {
    match &expression.kind {
        BoundExpressionKind::Literal(_)
        | BoundExpressionKind::Column { .. }
        | BoundExpressionKind::AggregateOutput { .. } => true,
        BoundExpressionKind::Unary {
            operator: UnaryOperator::Not | UnaryOperator::Plus,
            expression,
        }
        | BoundExpressionKind::IsNull { expression, .. } => is_proven_total(expression),
        BoundExpressionKind::ScalarFunction {
            function,
            arguments,
        } => {
            let metadata = scalar_function_metadata(*function);
            metadata.volatility == FunctionVolatility::Immutable
                && !metadata.may_error
                && arguments.iter().all(is_proven_total)
        }
        BoundExpressionKind::Binary {
            left,
            operator:
                BinaryOperator::And
                | BinaryOperator::Or
                | BinaryOperator::Equal
                | BinaryOperator::NotEqual,
            right,
        } => is_proven_total(left) && is_proven_total(right),
        BoundExpressionKind::Binary {
            left,
            operator:
                BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual,
            right,
        } => {
            left.data_type.logical_type != Some(LogicalType::Float64)
                && right.data_type.logical_type != Some(LogicalType::Float64)
                && is_proven_total(left)
                && is_proven_total(right)
        }
        BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::Aggregate { .. }
        | BoundExpressionKind::Cast { .. }
        | BoundExpressionKind::Unary {
            operator: UnaryOperator::Minus,
            ..
        }
        | BoundExpressionKind::Binary {
            operator:
                BinaryOperator::Concatenate
                | BinaryOperator::Add
                | BinaryOperator::Subtract
                | BinaryOperator::Multiply
                | BinaryOperator::Divide
                | BinaryOperator::Remainder,
            ..
        } => false,
    }
}

fn normalize_named_expressions(
    expressions: &[(BoundExpression, Option<String>)],
    report: &mut NormalizationReport,
) -> Vec<(BoundExpression, Option<String>)> {
    expressions
        .iter()
        .map(|(expression, name)| (normalize_expression(expression, report), name.clone()))
        .collect()
}

fn normalize_expressions(
    expressions: &[BoundExpression],
    report: &mut NormalizationReport,
) -> Vec<BoundExpression> {
    expressions
        .iter()
        .map(|expression| normalize_expression(expression, report))
        .collect()
}

fn normalize_expression(
    expression: &BoundExpression,
    report: &mut NormalizationReport,
) -> BoundExpression {
    let kind = match &expression.kind {
        BoundExpressionKind::Unary {
            operator,
            expression,
        } => BoundExpressionKind::Unary {
            operator: *operator,
            expression: Box::new(normalize_expression(expression, report)),
        },
        BoundExpressionKind::Binary {
            left,
            operator,
            right,
        } => BoundExpressionKind::Binary {
            left: Box::new(normalize_expression(left, report)),
            operator: *operator,
            right: Box::new(normalize_expression(right, report)),
        },
        BoundExpressionKind::IsNull {
            expression,
            negated,
        } => BoundExpressionKind::IsNull {
            expression: Box::new(normalize_expression(expression, report)),
            negated: *negated,
        },
        BoundExpressionKind::Cast { expression, target } => BoundExpressionKind::Cast {
            expression: Box::new(normalize_expression(expression, report)),
            target: *target,
        },
        BoundExpressionKind::ScalarFunction {
            function,
            arguments,
        } => BoundExpressionKind::ScalarFunction {
            function: *function,
            arguments: normalize_expressions(arguments, report),
        },
        BoundExpressionKind::Aggregate {
            function,
            expression,
        } => BoundExpressionKind::Aggregate {
            function: *function,
            expression: expression
                .as_ref()
                .map(|expression| Box::new(normalize_expression(expression, report))),
        },
        BoundExpressionKind::Literal(_)
        | BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::Column { .. }
        | BoundExpressionKind::AggregateOutput { .. } => expression.kind.clone(),
    };
    let normalized = BoundExpression {
        kind,
        data_type: expression.data_type,
        span: expression.span,
    };
    if !is_constant(&normalized) || matches!(normalized.kind, BoundExpressionKind::Literal(_)) {
        return normalized;
    }
    let Ok(value) = evaluate(&normalized, &[], &Parameters::default()) else {
        return normalized;
    };
    let Some(literal) = scalar_literal(value) else {
        return normalized;
    };
    report.expressions_folded += 1;
    BoundExpression {
        kind: BoundExpressionKind::Literal(literal),
        ..normalized
    }
}

fn is_constant(expression: &BoundExpression) -> bool {
    match &expression.kind {
        BoundExpressionKind::Literal(_) => true,
        BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::Column { .. }
        | BoundExpressionKind::AggregateOutput { .. }
        | BoundExpressionKind::Aggregate { .. } => false,
        BoundExpressionKind::Unary { expression, .. }
        | BoundExpressionKind::IsNull { expression, .. }
        | BoundExpressionKind::Cast { expression, .. } => is_constant(expression),
        BoundExpressionKind::Binary { left, right, .. } => is_constant(left) && is_constant(right),
        BoundExpressionKind::ScalarFunction {
            function,
            arguments,
        } => {
            scalar_function_metadata(*function).volatility == FunctionVolatility::Immutable
                && arguments.iter().all(is_constant)
        }
    }
}

fn scalar_literal(value: ScalarValue) -> Option<Literal> {
    match value {
        ScalarValue::Null => Some(Literal::Null),
        ScalarValue::Boolean(value) => Some(Literal::Boolean(value)),
        ScalarValue::Int64(value) => Some(Literal::Number(value.to_string())),
        ScalarValue::UInt64(value) => Some(Literal::Number(value.to_string())),
        ScalarValue::Float64(value) => {
            let mut authored = value.to_string();
            if !authored.contains('.') && !authored.contains('e') && !authored.contains('E') {
                authored.push_str(".0");
            }
            Some(Literal::Number(authored))
        }
        ScalarValue::Text(value) => Some(Literal::String(value)),
        ScalarValue::Blob(_) | ScalarValue::Vector(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bind, lower, parse};
    use coheryn_catalog::{
        ColumnDescriptor, ColumnId, LogicalType, ObjectId, SystemCatalogSnapshot, TableDescriptor,
    };
    use coheryn_page::PageId;

    #[test]
    fn folds_total_constants_and_removes_true_filter() {
        let catalog = empty_catalog();
        let plan = lower(
            &bind(
                &parse("SELECT 1 + 2 * 3, NULL IS NULL, 'a' || 'b' WHERE 1 = 1").unwrap(),
                &catalog,
            )
            .unwrap(),
        );
        let normalized = normalize(&plan);
        assert_eq!(normalized.report.filters_removed, 1);
        assert!(normalized.report.expressions_folded >= 4);
        let LogicalOperator::Project { input, expressions } = normalized.plan.root else {
            panic!("expected projection")
        };
        assert!(matches!(*input, LogicalOperator::Values { .. }));
        assert!(expressions
            .iter()
            .all(|(expression, _)| matches!(expression.kind, BoundExpressionKind::Literal(_))));
    }

    #[test]
    fn folds_immutable_scalar_calls_and_only_successful_casts() {
        let catalog = catalog();
        let folded = normalize(&lower(
            &bind(
                &parse("SELECT LOWER('ABC'), LENGTH('é'), CAST('7' AS INT64)").unwrap(),
                &catalog,
            )
            .unwrap(),
        ));
        assert_eq!(folded.report.expressions_folded, 3);
        let LogicalOperator::Project { expressions, .. } = folded.plan.root else {
            panic!("expected projection")
        };
        assert!(expressions
            .iter()
            .all(|(expression, _)| matches!(expression.kind, BoundExpressionKind::Literal(_))));

        let invalid = normalize(&lower(
            &bind(
                &parse("SELECT CAST('not-a-number' AS INT64)").unwrap(),
                &catalog,
            )
            .unwrap(),
        ));
        assert_eq!(invalid.report.expressions_folded, 0);
        let LogicalOperator::Project { expressions, .. } = invalid.plan.root else {
            panic!("expected projection")
        };
        assert!(matches!(
            expressions[0].0.kind,
            BoundExpressionKind::Cast { .. }
        ));
    }

    #[test]
    fn preserves_runtime_errors_and_parameters() {
        let catalog = empty_catalog();
        for sql in ["SELECT 1 / 0", "SELECT $1 + 1"] {
            let plan = lower(&bind(&parse(sql).unwrap(), &catalog).unwrap());
            let normalized = normalize(&plan);
            assert_eq!(normalized.report.expressions_folded, 0, "{sql}");
            let LogicalOperator::Project { expressions, .. } = normalized.plan.root else {
                panic!("expected projection")
            };
            assert!(matches!(
                expressions[0].0.kind,
                BoundExpressionKind::Binary { .. }
            ));
        }

        let mut error_plan = lower(&bind(&parse("SELECT 1 / 0").unwrap(), &catalog).unwrap());
        let false_plan = lower(&bind(&parse("SELECT 1 WHERE FALSE").unwrap(), &catalog).unwrap());
        let LogicalOperator::Project { input, .. } = false_plan.root else {
            panic!("expected projection")
        };
        let LogicalOperator::Filter { predicate, .. } = *input else {
            panic!("expected false filter")
        };
        error_plan.root = LogicalOperator::Filter {
            input: Box::new(error_plan.root),
            predicate,
        };
        let normalized = normalize(&error_plan);
        assert_eq!(normalized.report.empty_relations, 0);
        let LogicalOperator::Filter { input, .. } = normalized.plan.root else {
            panic!("error-ordering filter was incorrectly removed")
        };
        assert!(matches!(*input, LogicalOperator::Project { .. }));
    }

    #[test]
    fn merges_only_adjacent_filters_proven_total_under_three_valued_logic() {
        let catalog = catalog();
        let inner = predicate("SELECT id FROM events WHERE id > 0", &catalog);
        let outer = predicate("SELECT id FROM events WHERE id IS NOT NULL", &catalog);
        let plan = nested_filter_plan(inner.clone(), outer.clone(), &catalog);
        let normalized = normalize(&plan);
        assert_eq!(normalized.report.filters_merged, 1);
        let LogicalOperator::Project { input, .. } = normalized.plan.root else {
            panic!("expected projection")
        };
        let LogicalOperator::Filter { input, predicate } = *input else {
            panic!("expected merged filter")
        };
        assert!(matches!(*input, LogicalOperator::TableScan { .. }));
        assert!(matches!(
            predicate.kind,
            BoundExpressionKind::Binary {
                operator: BinaryOperator::And,
                ..
            }
        ));
        for value in [
            ScalarValue::Null,
            ScalarValue::Int64(-1),
            ScalarValue::Int64(1),
        ] {
            let separate = passes(&inner, &value) && passes(&outer, &value);
            assert_eq!(passes(&predicate, &value), separate);
        }
    }

    #[test]
    fn preserves_filter_boundaries_that_guard_errors_parameters_and_nan() {
        let catalog = catalog();
        for (inner_sql, outer_sql) in [
            (
                "SELECT id FROM events WHERE id != 0",
                "SELECT id FROM events WHERE 1 / id > 0",
            ),
            (
                "SELECT id FROM events WHERE id > 0",
                "SELECT id FROM events WHERE id > $1",
            ),
            (
                "SELECT id FROM events WHERE score IS NOT NULL",
                "SELECT id FROM events WHERE score > 0.0",
            ),
        ] {
            let plan = nested_filter_plan(
                predicate(inner_sql, &catalog),
                predicate(outer_sql, &catalog),
                &catalog,
            );
            let normalized = normalize(&plan);
            assert_eq!(normalized.report.filters_merged, 0, "{outer_sql}");
            let LogicalOperator::Project { input, .. } = normalized.plan.root else {
                panic!("expected projection")
            };
            let LogicalOperator::Filter { input, .. } = *input else {
                panic!("expected outer filter")
            };
            assert!(matches!(*input, LogicalOperator::Filter { .. }));
        }
    }

    #[test]
    fn removes_only_exact_stable_identity_projections() {
        let catalog = catalog();
        let mut plan = select_plan("SELECT id FROM events", &catalog);
        let LogicalOperator::Project { expressions, .. } = &plan.root else {
            panic!("expected projection")
        };
        let identity = expressions.clone();
        plan.root = LogicalOperator::Project {
            input: Box::new(plan.root.clone()),
            expressions: identity.clone(),
        };
        let normalized = normalize(&plan);
        assert_eq!(normalized.report.projections_removed, 1);
        let LogicalOperator::Project { input, .. } = normalized.plan.root else {
            panic!("expected retained inner projection")
        };
        assert!(matches!(*input, LogicalOperator::TableScan { .. }));

        plan.root = LogicalOperator::Project {
            input: Box::new(plan.root),
            expressions: vec![identity[0].clone(), identity[0].clone()],
        };
        let normalized = normalize(&plan);
        assert_eq!(normalized.report.projections_removed, 1);
        let LogicalOperator::Project { input, .. } = normalized.plan.root else {
            panic!("expected non-identity outer projection")
        };
        assert!(matches!(*input, LogicalOperator::Project { .. }));
    }

    fn passes(predicate: &BoundExpression, value: &ScalarValue) -> bool {
        matches!(
            evaluate(
                predicate,
                std::slice::from_ref(value),
                &Parameters::default()
            ),
            Ok(ScalarValue::Boolean(true))
        )
    }

    fn predicate(sql: &str, catalog: &SystemCatalogSnapshot) -> BoundExpression {
        let plan = select_plan(sql, catalog);
        let LogicalOperator::Project { input, .. } = plan.root else {
            panic!("expected projection")
        };
        let LogicalOperator::Filter { predicate, .. } = *input else {
            panic!("expected filter")
        };
        predicate
    }

    fn nested_filter_plan(
        inner: BoundExpression,
        outer: BoundExpression,
        catalog: &SystemCatalogSnapshot,
    ) -> LogicalPlan {
        let mut plan = select_plan("SELECT id FROM events", catalog);
        let LogicalOperator::Project { input, .. } = &mut plan.root else {
            panic!("expected projection")
        };
        let relation = (**input).clone();
        *input = Box::new(LogicalOperator::Filter {
            input: Box::new(LogicalOperator::Filter {
                input: Box::new(relation),
                predicate: inner,
            }),
            predicate: outer,
        });
        plan
    }

    fn select_plan(sql: &str, catalog: &SystemCatalogSnapshot) -> LogicalPlan {
        lower(&bind(&parse(sql).unwrap(), catalog).unwrap())
    }

    fn catalog() -> SystemCatalogSnapshot {
        SystemCatalogSnapshot {
            generation: 1,
            next_object_id: 2,
            next_column_id: 3,
            objects: Vec::new(),
            tables: vec![TableDescriptor {
                object_id: ObjectId::new(1).unwrap(),
                schema_version: 1,
                name: "events".into(),
                row_directory_root: PageId(20),
                columns: vec![
                    ColumnDescriptor {
                        column_id: ColumnId::new(1).unwrap(),
                        ordinal: 0,
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: true,
                    },
                    ColumnDescriptor {
                        column_id: ColumnId::new(2).unwrap(),
                        ordinal: 1,
                        name: "score".into(),
                        logical_type: LogicalType::Float64,
                        nullable: true,
                    },
                ],
            }],
            indexes: Vec::new(),
            statistics: Vec::new(),
            vector_segments: Vec::new(),
            hnsw_indexes: Vec::new(),
            full_text_indexes: Vec::new(),
            ai_objects: Vec::new(),
        }
    }

    fn empty_catalog() -> SystemCatalogSnapshot {
        SystemCatalogSnapshot {
            generation: 0,
            next_object_id: 1,
            next_column_id: 1,
            objects: Vec::new(),
            tables: Vec::new(),
            indexes: Vec::new(),
            statistics: Vec::new(),
            vector_segments: Vec::new(),
            hnsw_indexes: Vec::new(),
            full_text_indexes: Vec::new(),
            ai_objects: Vec::new(),
        }
    }
}
