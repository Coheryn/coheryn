use crate::{
    Assignment, BinaryOperator, ColumnDefinition, CreateIndexStatement, CreateTableStatement,
    DeleteStatement, Diagnostic, DropIndexStatement, DropTableStatement, Expression,
    ExpressionKind, HybridSearchClause, InsertStatement, JoinKind, Literal, NullOrdering,
    Parameter, ReindexStatement, SelectItem, SelectStatement, SortDirection, Span, Spanned,
    SqlIdentifier, Statement, StatementKind, UnaryOperator, UpdateStatement,
};
use coheryn_candidate::MAX_CANDIDATES;
use coheryn_catalog::{
    ColumnDescriptor, ColumnId, LogicalType, ObjectId, SystemCatalogSnapshot, TableDescriptor,
};
use coheryn_vector::{DenseVector, VectorElementType, VectorType};
use std::collections::HashSet;

/// One schema-version dependency used for prepared-plan invalidation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SchemaDependency {
    /// Referenced catalog object.
    pub object_id: ObjectId,
    /// Required table schema version.
    pub schema_version: u32,
}

/// Fully bound statement plus its catalog compatibility boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundStatement {
    /// Catalog generation observed while binding.
    pub catalog_generation: u64,
    /// Referenced object schema versions.
    pub dependencies: Vec<SchemaDependency>,
    /// Typed bound statement.
    pub kind: BoundStatementKind,
}

impl BoundStatement {
    /// Returns whether every referenced object retains its bound schema version.
    ///
    /// Unrelated catalog-generation changes do not invalidate this statement.
    pub fn is_compatible_with(&self, catalog: &SystemCatalogSnapshot) -> bool {
        self.dependencies.iter().all(|dependency| {
            catalog.tables.iter().any(|table| {
                table.object_id == dependency.object_id
                    && table.schema_version == dependency.schema_version
            })
        })
    }
}

/// Initial bound statement family.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundStatementKind {
    /// Typed single-input query.
    Select(BoundSelect),
    /// Validated catalog table creation.
    CreateTable(BoundCreateTable),
    /// Resolved single-column index creation.
    CreateIndex(BoundCreateIndex),
    /// Resolved catalog table removal.
    DropTable(BoundDropTable),
    /// Resolved index removal.
    DropIndex(BoundDropIndex),
    /// Typed row insertion.
    Insert(BoundInsert),
    /// Typed row update.
    Update(BoundUpdate),
    /// Typed row deletion.
    Delete(BoundDelete),
    /// `BEGIN` transaction control.
    Begin,
    /// `COMMIT` transaction control.
    Commit,
    /// `ROLLBACK` transaction control.
    Rollback,
    /// Governed clean checkpoint.
    Checkpoint,
    /// Governed bounded vacuum.
    Vacuum,
    /// Durable statistics collection.
    Analyze,
    /// Resolved atomic index rebuild.
    Reindex(BoundReindex),
    /// Deep integrity validation.
    IntegrityCheck,
    /// Bound statement plan inspection/measurement.
    Explain(BoundExplain),
}

/// Bound `EXPLAIN [ANALYZE]` operation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundExplain {
    /// Whether to execute the wrapped statement.
    pub analyze: bool,
    /// Fully bound wrapped statement.
    pub statement: Box<BoundStatement>,
}

/// Validated catalog column creation metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundColumnDefinition {
    /// Authored persistent name.
    pub name: String,
    /// Resolved logical type.
    pub logical_type: LogicalType,
    /// Whether SQL NULL is accepted.
    pub nullable: bool,
}

/// Bound `CREATE TABLE` operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundCreateTable {
    /// Suppress duplicate-table failure.
    pub if_not_exists: bool,
    /// Whether the table already exists in this catalog generation.
    pub already_exists: bool,
    /// Authored persistent table name.
    pub name: String,
    /// Validated ordered columns.
    pub columns: Vec<BoundColumnDefinition>,
}

/// Bound `DROP TABLE` operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundDropTable {
    /// Suppress missing-table failure.
    pub if_exists: bool,
    /// Resolved table identity, absent only for `IF EXISTS` no-op.
    pub table_id: Option<ObjectId>,
    /// Authored table name used by the runtime operation.
    pub name: String,
}

/// Bound `CREATE INDEX` operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundCreateIndex {
    /// Suppress duplicate-index failure.
    pub if_not_exists: bool,
    /// Whether the index name already exists.
    pub already_exists: bool,
    /// Enforce non-NULL key uniqueness.
    pub unique: bool,
    /// Authored index name.
    pub name: String,
    /// Stable owning table identity.
    pub table_id: ObjectId,
    /// Authored table name used by the runtime operation.
    pub table_name: String,
    /// Stable indexed column identity.
    pub column_id: ColumnId,
    /// Authored column name used by the runtime operation.
    pub column_name: String,
}

/// Bound `DROP INDEX` operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundDropIndex {
    /// Suppress missing-index failure.
    pub if_exists: bool,
    /// Resolved index identity, absent only for an `IF EXISTS` no-op.
    pub index_id: Option<ObjectId>,
    /// Authored index name used by the runtime operation.
    pub name: String,
}

/// Bound `REINDEX` operation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundReindex {
    /// Stable index identity observed during binding.
    pub index_id: ObjectId,
    /// Authored index name used by runtime revalidation.
    pub name: String,
}

/// Bound `INSERT` operation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundInsert {
    /// Stable target table identity.
    pub table_id: ObjectId,
    /// Target columns in value-tuple order.
    pub columns: Vec<BoundTargetColumn>,
    /// Typed value tuples.
    pub rows: Vec<Vec<BoundExpression>>,
    /// Typed affected-row projection.
    pub returning: Vec<(BoundExpression, Option<String>)>,
}

/// One stable DML target column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundTargetColumn {
    /// Stable column identity.
    pub column_id: ColumnId,
    /// Current tuple ordinal.
    pub ordinal: u32,
    /// Required logical type.
    pub logical_type: LogicalType,
    /// Whether SQL NULL is accepted.
    pub nullable: bool,
}

/// One typed update assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundAssignment {
    /// Stable target column.
    pub target: BoundTargetColumn,
    /// Typed replacement expression.
    pub value: BoundExpression,
}

/// Bound `UPDATE` operation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundUpdate {
    /// Stable target table.
    pub table_id: ObjectId,
    /// Validated assignments.
    pub assignments: Vec<BoundAssignment>,
    /// Optional Boolean predicate.
    pub filter: Option<BoundExpression>,
    /// Typed affected-row projection.
    pub returning: Vec<(BoundExpression, Option<String>)>,
}

/// Bound `DELETE` operation.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundDelete {
    /// Stable target table.
    pub table_id: ObjectId,
    /// Optional Boolean predicate.
    pub filter: Option<BoundExpression>,
    /// Typed affected-row projection.
    pub returning: Vec<(BoundExpression, Option<String>)>,
}

/// Bound `SELECT` with wildcard expansion complete.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundSelect {
    /// Whether duplicate output rows are removed.
    pub distinct: bool,
    /// Stable input table identities in joined row order.
    pub table_ids: Vec<ObjectId>,
    /// Typed join operations in authored order.
    pub joins: Vec<BoundJoin>,
    /// Stable, validated hybrid retrieval request.
    pub hybrid_search: Option<BoundHybridSearch>,
    /// Ordered typed result expressions and authored aliases.
    pub projection: Vec<(BoundExpression, Option<String>)>,
    /// Optional Boolean predicate.
    pub filter: Option<BoundExpression>,
    /// Typed grouping expressions.
    pub group_by: Vec<BoundExpression>,
    /// Optional typed post-aggregation predicate.
    pub having: Option<BoundExpression>,
    /// Stable projected-column ordering keys.
    pub order_by: Vec<BoundOrderKey>,
    /// Optional integral row bound.
    pub limit: Option<BoundExpression>,
    /// Optional integral output offset.
    pub offset: Option<BoundExpression>,
}

/// Catalog-bound and resource-validated native hybrid retrieval request.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundHybridSearch {
    /// Stable source table identity.
    pub table_id: ObjectId,
    /// Stable text column identity.
    pub text_column_id: ColumnId,
    /// Stable vector column identity.
    pub vector_column_id: ColumnId,
    /// Catalog vector type/semantic-space contract.
    pub vector_type: VectorType,
    /// Authored text query.
    pub text_query: String,
    /// Finite dimension-matched F32 query vector.
    pub vector_query: DenseVector,
    /// Final fused row count.
    pub k: usize,
    /// Per-producer rank depth.
    pub candidate_depth: usize,
    /// Bounded ANN breadth.
    pub ef_search: usize,
    /// Nonnegative full-text rank weight.
    pub text_weight: f64,
    /// Nonnegative vector rank weight.
    pub vector_weight: f64,
    /// Positive reciprocal-rank constant.
    pub rank_constant: f64,
}

/// One bound join against the next table input.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundJoin {
    /// Requested relational semantics.
    pub kind: JoinKind,
    /// Stable right-hand table identity.
    pub table_id: ObjectId,
    /// Left row width before this join.
    pub left_width: u32,
    /// Right row width.
    pub right_width: u32,
    /// Boolean predicate over the concatenated left/right row.
    pub predicate: BoundExpression,
}

/// One bound ordering key over the projected row shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundOrderKey {
    /// Zero-based projected result ordinal.
    pub ordinal: u32,
    /// Projected value contract.
    pub data_type: BoundType,
    /// Value direction.
    pub direction: SortDirection,
    /// NULL placement independent of direction.
    pub null_ordering: NullOrdering,
}

/// Inferred logical type and nullability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundType {
    /// `None` represents context-dependent SQL NULL or a parameter not yet constrained.
    pub logical_type: Option<LogicalType>,
    /// Whether evaluation may produce SQL NULL.
    pub nullable: bool,
}

/// One source-spanned, typed bound expression.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundExpression {
    /// Resolved expression meaning.
    pub kind: BoundExpressionKind,
    /// Inferred output type.
    pub data_type: BoundType,
    /// Original expression source range.
    pub span: Span,
}

/// Initial stable-ID expression tree.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundExpressionKind {
    /// Authored literal.
    Literal(Literal),
    /// One-based positional parameter slot.
    Parameter(u32),
    /// Catalog-resolved table column.
    Column {
        /// Stable table identity.
        table_id: ObjectId,
        /// Stable column identity.
        column_id: ColumnId,
        /// Current row ordinal.
        ordinal: u32,
    },
    /// Planner-created reference to an aggregate operator output.
    AggregateOutput {
        /// Zero-based aggregate output ordinal.
        ordinal: usize,
    },
    /// Typed prefix operation.
    Unary {
        /// Operator.
        operator: UnaryOperator,
        /// Operand.
        expression: Box<BoundExpression>,
    },
    /// Typed infix operation.
    Binary {
        /// Left operand.
        left: Box<BoundExpression>,
        /// Operator.
        operator: BinaryOperator,
        /// Right operand.
        right: Box<BoundExpression>,
    },
    /// Null test, which is always non-null Boolean.
    IsNull {
        /// Tested expression.
        expression: Box<BoundExpression>,
        /// Whether `NOT` is present.
        negated: bool,
    },
    /// Checked explicit conversion.
    Cast {
        /// Typed input expression.
        expression: Box<BoundExpression>,
        /// Concrete target type.
        target: LogicalType,
    },
    /// Registry-resolved scalar call.
    ScalarFunction {
        /// Stable built-in function identity.
        function: ScalarFunction,
        /// Typed arguments.
        arguments: Vec<BoundExpression>,
    },
    /// Aggregate evaluated by a relational aggregate operator.
    Aggregate {
        /// Aggregate algorithm.
        function: AggregateFunction,
        /// Optional value expression; absent only for `COUNT(*)`.
        expression: Option<Box<BoundExpression>>,
    },
}

/// Initial SQL aggregate family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregateFunction {
    /// Count rows or non-NULL argument values.
    Count,
    /// Checked numeric sum.
    Sum,
    /// Minimum non-NULL value.
    Min,
    /// Maximum non-NULL value.
    Max,
}

/// Initial registry-backed scalar function family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScalarFunction {
    /// Absolute numeric magnitude with checked signed overflow.
    Abs,
    /// UTF-8 byte length for text or byte length for blobs.
    Length,
    /// Unicode lowercase conversion.
    Lower,
    /// Unicode uppercase conversion.
    Upper,
}

/// Planner-visible function volatility classification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FunctionVolatility {
    /// Identical arguments always produce an identical result.
    Immutable,
    /// Stable within one statement but not across statements.
    Stable,
    /// May change between calls and cannot be folded or duplicated.
    Volatile,
}

/// Safety metadata consumed by binding and normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScalarFunctionMetadata {
    /// Stable SQL name.
    pub name: &'static str,
    /// Volatility contract.
    pub volatility: FunctionVolatility,
    /// Whether valid typed arguments can still raise an execution error.
    pub may_error: bool,
}

/// Returns authoritative metadata for one built-in scalar function.
pub const fn scalar_function_metadata(function: ScalarFunction) -> ScalarFunctionMetadata {
    match function {
        ScalarFunction::Abs => ScalarFunctionMetadata {
            name: "ABS",
            volatility: FunctionVolatility::Immutable,
            may_error: true,
        },
        ScalarFunction::Length => ScalarFunctionMetadata {
            name: "LENGTH",
            volatility: FunctionVolatility::Immutable,
            may_error: false,
        },
        ScalarFunction::Lower => ScalarFunctionMetadata {
            name: "LOWER",
            volatility: FunctionVolatility::Immutable,
            may_error: false,
        },
        ScalarFunction::Upper => ScalarFunctionMetadata {
            name: "UPPER",
            volatility: FunctionVolatility::Immutable,
            may_error: false,
        },
    }
}

/// Binds one AST against an immutable system-catalog snapshot.
///
/// # Errors
///
/// Returns a source-spanned [`Diagnostic`] for unsupported statements, missing
/// or mismatched names, ambiguous qualification, invalid literals, or type errors.
pub fn bind(
    statement: &Statement,
    catalog: &SystemCatalogSnapshot,
) -> Result<BoundStatement, Diagnostic> {
    Binder::new(catalog).statement(statement)
}

struct Binder<'a> {
    catalog: &'a SystemCatalogSnapshot,
    anonymous_parameter: u32,
}

struct ScopeTable<'a> {
    table: &'a TableDescriptor,
    qualifier: SqlIdentifier,
    ordinal_base: u32,
    force_nullable: bool,
}

type SelectScope<'a> = (
    Vec<ScopeTable<'a>>,
    Vec<BoundJoin>,
    Vec<ObjectId>,
    Vec<SchemaDependency>,
);

impl<'a> Binder<'a> {
    const fn new(catalog: &'a SystemCatalogSnapshot) -> Self {
        Self {
            catalog,
            anonymous_parameter: 0,
        }
    }

    fn statement(mut self, statement: &Statement) -> Result<BoundStatement, Diagnostic> {
        let (kind, dependencies) = match &statement.kind {
            StatementKind::Select(select) => {
                let (bound, dependencies) = self.select(select)?;
                (BoundStatementKind::Select(bound), dependencies)
            }
            StatementKind::CreateTable(create) => (
                BoundStatementKind::CreateTable(self.create_table(create)?),
                Vec::new(),
            ),
            StatementKind::CreateIndex(create) => {
                let (bound, dependency) = self.create_index(create)?;
                (BoundStatementKind::CreateIndex(bound), vec![dependency])
            }
            StatementKind::DropTable(drop) => {
                let (bound, dependency) = self.drop_table(drop)?;
                (
                    BoundStatementKind::DropTable(bound),
                    dependency.into_iter().collect(),
                )
            }
            StatementKind::DropIndex(drop) => (
                BoundStatementKind::DropIndex(self.drop_index(drop)?),
                Vec::new(),
            ),
            StatementKind::Insert(insert) => {
                let (bound, dependency) = self.insert(insert)?;
                (BoundStatementKind::Insert(bound), vec![dependency])
            }
            StatementKind::Update(update) => {
                let (bound, dependency) = self.update(update)?;
                (BoundStatementKind::Update(bound), vec![dependency])
            }
            StatementKind::Delete(delete) => {
                let (bound, dependency) = self.delete(delete)?;
                (BoundStatementKind::Delete(bound), vec![dependency])
            }
            StatementKind::Begin => (BoundStatementKind::Begin, Vec::new()),
            StatementKind::Commit => (BoundStatementKind::Commit, Vec::new()),
            StatementKind::Rollback => (BoundStatementKind::Rollback, Vec::new()),
            StatementKind::Checkpoint => (BoundStatementKind::Checkpoint, Vec::new()),
            StatementKind::Vacuum => (BoundStatementKind::Vacuum, Vec::new()),
            StatementKind::Analyze => (BoundStatementKind::Analyze, Vec::new()),
            StatementKind::Reindex(reindex) => {
                let (bound, dependency) = self.reindex(reindex)?;
                (BoundStatementKind::Reindex(bound), vec![dependency])
            }
            StatementKind::IntegrityCheck => (BoundStatementKind::IntegrityCheck, Vec::new()),
            StatementKind::Explain(explain) => {
                if matches!(
                    explain.statement.kind,
                    StatementKind::Begin | StatementKind::Commit | StatementKind::Rollback
                ) {
                    return Err(Diagnostic::bind(
                        "SQL0224",
                        explain.statement.span,
                        "EXPLAIN does not accept transaction control statements",
                    ));
                }
                let statement = Binder::new(self.catalog).statement(&explain.statement)?;
                let dependencies = statement.dependencies.clone();
                (
                    BoundStatementKind::Explain(BoundExplain {
                        analyze: explain.analyze,
                        statement: Box::new(statement),
                    }),
                    dependencies,
                )
            }
        };
        Ok(BoundStatement {
            catalog_generation: self.catalog.generation,
            dependencies,
            kind,
        })
    }

    fn create_table(&self, create: &CreateTableStatement) -> Result<BoundCreateTable, Diagnostic> {
        validate_catalog_name(&create.name.value.value, create.name.span)?;
        let existing = self.lookup_table(&create.name.value);
        if existing.is_some() && !create.if_not_exists {
            return Err(Diagnostic::bind(
                "SQL0206",
                create.name.span,
                format!("table '{}' already exists", create.name.value.value),
            ));
        }
        let mut names = HashSet::new();
        let mut columns = Vec::with_capacity(create.columns.len());
        for column in &create.columns {
            validate_catalog_name(&column.name.value.value, column.name.span)?;
            let key = catalog_key(&column.name.value);
            if !names.insert(key) {
                return Err(Diagnostic::bind(
                    "SQL0207",
                    column.name.span,
                    format!("duplicate column '{}'", column.name.value.value),
                ));
            }
            columns.push(bind_column_definition(column)?);
        }
        Ok(BoundCreateTable {
            if_not_exists: create.if_not_exists,
            already_exists: existing.is_some(),
            name: create.name.value.value.clone(),
            columns,
        })
    }

    fn drop_table(
        &self,
        drop: &DropTableStatement,
    ) -> Result<(BoundDropTable, Option<SchemaDependency>), Diagnostic> {
        let table = self.lookup_table(&drop.name.value);
        if table.is_none() && !drop.if_exists {
            return Err(Diagnostic::bind(
                "SQL0201",
                drop.name.span,
                format!("table '{}' does not exist", drop.name.value.value),
            ));
        }
        Ok((
            BoundDropTable {
                if_exists: drop.if_exists,
                table_id: table.map(|table| table.object_id),
                name: drop.name.value.value.clone(),
            },
            table.map(schema_dependency),
        ))
    }

    fn create_index(
        &self,
        create: &CreateIndexStatement,
    ) -> Result<(BoundCreateIndex, SchemaDependency), Diagnostic> {
        validate_catalog_name(&create.name.value.value, create.name.span)?;
        let existing = self
            .catalog
            .indexes
            .iter()
            .find(|index| index.name.eq_ignore_ascii_case(&create.name.value.value));
        if existing.is_some() && !create.if_not_exists {
            return Err(Diagnostic::bind(
                "SQL0220",
                create.name.span,
                format!("index '{}' already exists", create.name.value.value),
            ));
        }
        let table = self.resolve_table(&create.table.value, create.table.span)?;
        let column = table
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(&create.column.value.value))
            .ok_or_else(|| {
                Diagnostic::bind(
                    "SQL0221",
                    create.column.span,
                    format!("column '{}' does not exist", create.column.value.value),
                )
            })?;
        Ok((
            BoundCreateIndex {
                if_not_exists: create.if_not_exists,
                already_exists: existing.is_some(),
                unique: create.unique,
                name: create.name.value.value.clone(),
                table_id: table.object_id,
                table_name: table.name.clone(),
                column_id: column.column_id,
                column_name: column.name.clone(),
            },
            schema_dependency(table),
        ))
    }

    fn drop_index(&self, drop: &DropIndexStatement) -> Result<BoundDropIndex, Diagnostic> {
        let index = self
            .catalog
            .indexes
            .iter()
            .find(|index| index.name.eq_ignore_ascii_case(&drop.name.value.value));
        if index.is_none() && !drop.if_exists {
            return Err(Diagnostic::bind(
                "SQL0222",
                drop.name.span,
                format!("index '{}' does not exist", drop.name.value.value),
            ));
        }
        Ok(BoundDropIndex {
            if_exists: drop.if_exists,
            index_id: index.map(|index| index.object_id),
            name: drop.name.value.value.clone(),
        })
    }

    fn reindex(
        &self,
        reindex: &ReindexStatement,
    ) -> Result<(BoundReindex, SchemaDependency), Diagnostic> {
        let index = self
            .catalog
            .indexes
            .iter()
            .find(|index| index.name.eq_ignore_ascii_case(&reindex.name.value.value))
            .ok_or_else(|| {
                Diagnostic::bind(
                    "SQL0222",
                    reindex.name.span,
                    format!("index '{}' does not exist", reindex.name.value.value),
                )
            })?;
        let table = self
            .catalog
            .tables
            .iter()
            .find(|table| table.object_id == index.table_id)
            .ok_or_else(|| {
                Diagnostic::bind("SQL0223", reindex.name.span, "index table does not exist")
            })?;
        Ok((
            BoundReindex {
                index_id: index.object_id,
                name: index.name.clone(),
            },
            schema_dependency(table),
        ))
    }

    fn insert(
        &mut self,
        insert: &InsertStatement,
    ) -> Result<(BoundInsert, SchemaDependency), Diagnostic> {
        let table = self.resolve_table(&insert.table.value, insert.table.span)?;
        let columns = if insert.columns.is_empty() {
            table.columns.iter().map(target_column).collect()
        } else {
            let mut seen = HashSet::new();
            let mut columns = Vec::with_capacity(insert.columns.len());
            for authored in &insert.columns {
                let column = resolve_column(table, &authored.value).ok_or_else(|| {
                    Diagnostic::bind(
                        "SQL0202",
                        authored.span,
                        format!("column '{}' does not exist", authored.value.value),
                    )
                })?;
                if !seen.insert(column.column_id) {
                    return Err(Diagnostic::bind(
                        "SQL0207",
                        authored.span,
                        format!(
                            "column '{}' is targeted more than once",
                            authored.value.value
                        ),
                    ));
                }
                columns.push(target_column(column));
            }
            columns
        };
        let mut rows = Vec::with_capacity(insert.rows.len());
        for row in &insert.rows {
            if row.len() != columns.len() {
                return Err(Diagnostic::bind(
                    "SQL0208",
                    insert.table.span,
                    format!(
                        "INSERT row has {} values for {} target columns",
                        row.len(),
                        columns.len()
                    ),
                ));
            }
            let mut values = Vec::with_capacity(row.len());
            for (expression, target) in row.iter().zip(&columns) {
                let value = self.expression(expression, None, None)?;
                require_assignment(target, &value)?;
                values.push(value);
            }
            rows.push(values);
        }
        let returning = self.returning(&insert.returning, table)?;
        Ok((
            BoundInsert {
                table_id: table.object_id,
                columns,
                rows,
                returning,
            },
            schema_dependency(table),
        ))
    }

    fn update(
        &mut self,
        update: &UpdateStatement,
    ) -> Result<(BoundUpdate, SchemaDependency), Diagnostic> {
        let table = self.resolve_table(&update.table.value, update.table.span)?;
        let qualifier = &update.table.value;
        let mut seen = HashSet::new();
        let mut assignments = Vec::with_capacity(update.assignments.len());
        for assignment in &update.assignments {
            let column = resolve_column(table, &assignment.column.value).ok_or_else(|| {
                Diagnostic::bind(
                    "SQL0202",
                    assignment.column.span,
                    format!("column '{}' does not exist", assignment.column.value.value),
                )
            })?;
            if !seen.insert(column.column_id) {
                return Err(Diagnostic::bind(
                    "SQL0207",
                    assignment.column.span,
                    format!("column '{}' is assigned more than once", column.name),
                ));
            }
            assignments.push(self.assignment(assignment, table, qualifier, column)?);
        }
        let filter = self.predicate(update.filter.as_ref(), table, qualifier)?;
        let returning = self.returning(&update.returning, table)?;
        Ok((
            BoundUpdate {
                table_id: table.object_id,
                assignments,
                filter,
                returning,
            },
            schema_dependency(table),
        ))
    }

    fn assignment(
        &mut self,
        assignment: &Assignment,
        table: &TableDescriptor,
        qualifier: &SqlIdentifier,
        column: &ColumnDescriptor,
    ) -> Result<BoundAssignment, Diagnostic> {
        let value = self.expression(&assignment.value, Some(table), Some(qualifier))?;
        let target = target_column(column);
        require_assignment(&target, &value)?;
        Ok(BoundAssignment { target, value })
    }

    fn delete(
        &mut self,
        delete: &DeleteStatement,
    ) -> Result<(BoundDelete, SchemaDependency), Diagnostic> {
        let table = self.resolve_table(&delete.table.value, delete.table.span)?;
        let filter = self.predicate(delete.filter.as_ref(), table, &delete.table.value)?;
        let returning = self.returning(&delete.returning, table)?;
        Ok((
            BoundDelete {
                table_id: table.object_id,
                filter,
                returning,
            },
            schema_dependency(table),
        ))
    }

    fn predicate(
        &mut self,
        expression: Option<&Expression>,
        table: &TableDescriptor,
        qualifier: &SqlIdentifier,
    ) -> Result<Option<BoundExpression>, Diagnostic> {
        let bound = expression
            .map(|expression| self.expression(expression, Some(table), Some(qualifier)))
            .transpose()?;
        if let Some(bound) = &bound {
            require_type(bound, LogicalType::Boolean, "WHERE predicate")?;
        }
        Ok(bound)
    }

    fn returning(
        &mut self,
        items: &[SelectItem],
        table: &TableDescriptor,
    ) -> Result<Vec<(BoundExpression, Option<String>)>, Diagnostic> {
        let qualifier = SqlIdentifier {
            value: table.name.clone(),
            quoted: false,
        };
        let mut output = Vec::new();
        for item in items {
            if matches!(item.expression.kind, ExpressionKind::Wildcard) {
                for column in &table.columns {
                    output.push((bound_column(table, column, item.expression.span), None));
                }
            } else {
                output.push((
                    self.expression(&item.expression, Some(table), Some(&qualifier))?,
                    item.alias.as_ref().map(|alias| alias.value.value.clone()),
                ));
            }
        }
        Ok(output)
    }

    fn select(
        &mut self,
        select: &SelectStatement,
    ) -> Result<(BoundSelect, Vec<SchemaDependency>), Diagnostic> {
        let (scope, joins, table_ids, dependencies) = self.select_scope(select)?;
        let projection = self.select_projection(select, &scope)?;
        if let Some(filter) = select
            .filter
            .as_ref()
            .filter(|expression| contains_aggregate_syntax(expression))
        {
            return Err(Diagnostic::bind(
                "SQL0209",
                filter.span,
                "aggregate functions are not allowed in WHERE",
            ));
        }
        let filter = select
            .filter
            .as_ref()
            .map(|expression| self.expression_scoped(expression, &scope))
            .transpose()?;
        if let Some(filter) = &filter {
            if contains_aggregate(filter) {
                return Err(Diagnostic::bind(
                    "SQL0209",
                    filter.span,
                    "aggregate functions are not allowed in WHERE",
                ));
            }
            require_type(filter, LogicalType::Boolean, "WHERE predicate")?;
        }
        let group_by = self.select_grouping(select, &scope)?;
        let having = select
            .having
            .as_ref()
            .map(|expression| self.expression_scoped(expression, &scope))
            .transpose()?;
        if let Some(having) = &having {
            require_type(having, LogicalType::Boolean, "HAVING predicate")?;
        }
        validate_aggregate_query(&projection, &group_by, having.as_ref())?;
        let order_by = self.select_ordering(select, &scope, &projection)?;
        let limit = self.integral_clause_scoped(select.limit.as_ref(), &scope, "LIMIT")?;
        let offset = self.integral_clause_scoped(select.offset.as_ref(), &scope, "OFFSET")?;
        let hybrid_search = select
            .hybrid_search
            .as_ref()
            .map(|hybrid| Self::bind_hybrid_search(select, hybrid, &scope))
            .transpose()?;
        Ok((
            BoundSelect {
                distinct: select.distinct,
                table_ids,
                joins,
                hybrid_search,
                projection,
                filter,
                group_by,
                having,
                order_by,
                limit,
                offset,
            },
            dependencies,
        ))
    }

    #[allow(clippy::too_many_lines)] // Validation remains ordered to mirror the canonical clause.
    fn bind_hybrid_search(
        select: &SelectStatement,
        hybrid: &HybridSearchClause,
        scope: &[ScopeTable<'a>],
    ) -> Result<BoundHybridSearch, Diagnostic> {
        if scope.len() != 1
            || !select.joins.is_empty()
            || select.distinct
            || !select.group_by.is_empty()
            || select.having.is_some()
            || !select.order_by.is_empty()
            || select.offset.is_some()
        {
            return Err(Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                "SEARCH HYBRID requires one unjoined table and disallows DISTINCT, GROUP BY, HAVING, ORDER BY, and OFFSET",
            ));
        }
        if select
            .projection
            .iter()
            .any(|item| contains_aggregate_syntax(&item.expression))
        {
            return Err(Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                "SEARCH HYBRID projection cannot contain aggregates",
            ));
        }
        let table = scope[0].table;
        let text_column = resolve_column(table, &hybrid.text_column.value).ok_or_else(|| {
            Diagnostic::bind(
                "SQL0212",
                hybrid.text_column.span,
                format!(
                    "unknown hybrid text column '{}'",
                    hybrid.text_column.value.value
                ),
            )
        })?;
        if text_column.logical_type != LogicalType::Text {
            return Err(type_error(
                hybrid.text_column.span,
                "SEARCH HYBRID text column must be TEXT",
            ));
        }
        let vector_column =
            resolve_column(table, &hybrid.vector_column.value).ok_or_else(|| {
                Diagnostic::bind(
                    "SQL0212",
                    hybrid.vector_column.span,
                    format!(
                        "unknown hybrid vector column '{}'",
                        hybrid.vector_column.value.value
                    ),
                )
            })?;
        let LogicalType::Vector(vector_type) = vector_column.logical_type else {
            return Err(type_error(
                hybrid.vector_column.span,
                "SEARCH HYBRID vector column must be VECTOR",
            ));
        };
        if vector_type.element_type() != VectorElementType::F32 {
            return Err(type_error(
                hybrid.vector_column.span,
                "SEARCH HYBRID SQL vector literals currently require an F32 vector column",
            ));
        }
        let values = hybrid
            .vector_query
            .iter()
            .map(|value| {
                value
                    .value
                    .parse::<f32>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        Diagnostic::bind(
                            "SQL0212",
                            value.span,
                            "hybrid vector component must be finite F32",
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let vector_query = DenseVector::from_f32(&values).map_err(|error| {
            Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                format!("invalid hybrid vector query: {error}"),
            )
        })?;
        if vector_query.dimensions() != vector_type.dimensions() {
            return Err(Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                "hybrid vector query dimensions disagree with the selected column",
            ));
        }
        let text_weight = finite_f64(&hybrid.text_weight, "TEXT_WEIGHT")?;
        let vector_weight = finite_f64(&hybrid.vector_weight, "VECTOR_WEIGHT")?;
        let rank_constant = finite_f64(&hybrid.rank_constant, "RANK_CONSTANT")?;
        if text_weight < 0.0
            || vector_weight < 0.0
            || !((text_weight + vector_weight).is_finite() && text_weight + vector_weight > 0.0)
            || rank_constant <= 0.0
        {
            return Err(Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                "hybrid weights must be nonnegative with positive total and RANK_CONSTANT must be positive",
            ));
        }
        let k = positive_select_limit(select.limit.as_ref(), hybrid.span)?;
        let candidate_depth = bounded_usize(&hybrid.candidate_depth, "CANDIDATE_DEPTH")?;
        let ef_search = bounded_usize(&hybrid.ef_search, "EF_SEARCH")?;
        if candidate_depth < k || ef_search < candidate_depth {
            return Err(Diagnostic::bind(
                "SQL0212",
                hybrid.span,
                "SEARCH HYBRID requires LIMIT <= CANDIDATE_DEPTH <= EF_SEARCH",
            ));
        }
        Ok(BoundHybridSearch {
            table_id: table.object_id,
            text_column_id: text_column.column_id,
            vector_column_id: vector_column.column_id,
            vector_type,
            text_query: hybrid.text_query.value.clone(),
            vector_query,
            k,
            candidate_depth,
            ef_search,
            text_weight,
            vector_weight,
            rank_constant,
        })
    }

    fn select_scope(&mut self, select: &SelectStatement) -> Result<SelectScope<'a>, Diagnostic> {
        let mut scope = Vec::new();
        let mut table_ids = Vec::new();
        let mut dependencies = Vec::new();
        if let Some(reference) = &select.from {
            let table_id = self.push_scope_table(&mut scope, reference)?;
            table_ids.push(table_id);
            dependencies.push(schema_dependency(scope[0].table));
        }
        let mut joins = Vec::with_capacity(select.joins.len());
        for join in &select.joins {
            let left_width = scope_width(&scope, join.span)?;
            let table_id = self.push_scope_table(&mut scope, &join.table)?;
            table_ids.push(table_id);
            let right = scope.last().expect("right scope exists");
            dependencies.push(schema_dependency(right.table));
            let right_width = u32::try_from(right.table.columns.len())
                .map_err(|_| Diagnostic::bind("SQL0211", join.span, "joined row is too wide"))?;
            if contains_aggregate_syntax(&join.predicate) {
                return Err(Diagnostic::bind(
                    "SQL0211",
                    join.predicate.span,
                    "aggregate functions are not allowed in JOIN ON",
                ));
            }
            let predicate = self.expression_scoped(&join.predicate, &scope)?;
            require_type(&predicate, LogicalType::Boolean, "JOIN ON predicate")?;
            let right_index = scope.len() - 1;
            if matches!(join.kind, JoinKind::RightOuter | JoinKind::FullOuter) {
                for entry in &mut scope[..right_index] {
                    entry.force_nullable = true;
                }
            }
            if matches!(join.kind, JoinKind::LeftOuter | JoinKind::FullOuter) {
                scope[right_index].force_nullable = true;
            }
            joins.push(BoundJoin {
                kind: join.kind,
                table_id,
                left_width,
                right_width,
                predicate,
            });
            if matches!(join.kind, JoinKind::LeftSemi | JoinKind::LeftAnti) {
                scope.pop();
            }
        }
        Ok((scope, joins, table_ids, dependencies))
    }

    fn select_ordering(
        &mut self,
        select: &SelectStatement,
        scope: &[ScopeTable<'_>],
        projection: &[(BoundExpression, Option<String>)],
    ) -> Result<Vec<BoundOrderKey>, Diagnostic> {
        let mut order_by = Vec::with_capacity(select.order_by.len());
        for item in &select.order_by {
            let alias_ordinal = order_alias_ordinal(&item.expression, projection)?;
            let ordinal_index = if let Some(ordinal) = alias_ordinal {
                ordinal
            } else {
                let expression = self.expression_scoped(&item.expression, scope)?;
                projection
                    .iter()
                    .position(|(projected, _)| same_bound_expression(projected, &expression))
                    .ok_or_else(|| {
                        Diagnostic::bind(
                            "SQL0208",
                            item.expression.span,
                            "ORDER BY expression must appear in the SELECT list",
                        )
                    })?
            };
            let data_type = projection[ordinal_index].0.data_type;
            let ordinal = u32::try_from(ordinal_index).map_err(|_| {
                Diagnostic::bind(
                    "SQL0208",
                    item.expression.span,
                    "too many projected columns",
                )
            })?;
            order_by.push(BoundOrderKey {
                ordinal,
                data_type,
                direction: item.direction,
                null_ordering: item.null_ordering,
            });
        }
        Ok(order_by)
    }

    fn select_projection(
        &mut self,
        select: &SelectStatement,
        scope: &[ScopeTable<'_>],
    ) -> Result<Vec<(BoundExpression, Option<String>)>, Diagnostic> {
        let mut projection = Vec::new();
        for item in &select.projection {
            if matches!(item.expression.kind, ExpressionKind::Wildcard) {
                if scope.is_empty() {
                    return Err(Diagnostic::bind(
                        "SQL0203",
                        item.expression.span,
                        "wildcard projection requires a table input",
                    ));
                }
                for entry in scope {
                    for column in &entry.table.columns {
                        projection.push((
                            bound_column_at(
                                entry.table,
                                column,
                                entry.ordinal_base,
                                entry.force_nullable,
                                item.expression.span,
                            ),
                            None,
                        ));
                    }
                }
            } else {
                projection.push((
                    self.expression_scoped(&item.expression, scope)?,
                    item.alias.as_ref().map(|alias| alias.value.value.clone()),
                ));
            }
        }
        Ok(projection)
    }

    fn select_grouping(
        &mut self,
        select: &SelectStatement,
        scope: &[ScopeTable<'_>],
    ) -> Result<Vec<BoundExpression>, Diagnostic> {
        let group_by = select
            .group_by
            .iter()
            .map(|expression| self.expression_scoped(expression, scope))
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(expression) = group_by
            .iter()
            .find(|expression| contains_aggregate(expression))
        {
            return Err(Diagnostic::bind(
                "SQL0209",
                expression.span,
                "aggregate functions are not allowed in GROUP BY",
            ));
        }
        Ok(group_by)
    }

    fn integral_clause_scoped(
        &mut self,
        expression: Option<&Expression>,
        scope: &[ScopeTable<'_>],
        clause: &str,
    ) -> Result<Option<BoundExpression>, Diagnostic> {
        let bound = expression
            .map(|expression| self.expression_scoped(expression, scope))
            .transpose()?;
        if let Some(bound) = &bound {
            if !matches!(
                bound.data_type.logical_type,
                None | Some(LogicalType::Int64 | LogicalType::UInt64)
            ) {
                return Err(type_error(
                    bound.span,
                    format!("{clause} requires an integer"),
                ));
            }
        }
        Ok(bound)
    }

    fn push_scope_table(
        &self,
        scope: &mut Vec<ScopeTable<'a>>,
        reference: &crate::TableReference,
    ) -> Result<ObjectId, Diagnostic> {
        let table = self.resolve_table(&reference.name.value, reference.name.span)?;
        let qualifier = reference
            .alias
            .as_ref()
            .map_or_else(|| reference.name.value.clone(), |alias| alias.value.clone());
        if scope
            .iter()
            .any(|entry| names_match(&entry.qualifier, &qualifier))
        {
            return Err(Diagnostic::bind(
                "SQL0211",
                reference.span,
                format!("duplicate table qualifier '{}'", qualifier.value),
            ));
        }
        let ordinal_base = scope.last().map_or(Ok(0), |entry| {
            u32::try_from(entry.table.columns.len())
                .ok()
                .and_then(|width| entry.ordinal_base.checked_add(width))
                .ok_or_else(|| {
                    Diagnostic::bind("SQL0211", reference.span, "joined row is too wide")
                })
        })?;
        scope.push(ScopeTable {
            table,
            qualifier,
            ordinal_base,
            force_nullable: false,
        });
        Ok(table.object_id)
    }

    fn expression(
        &mut self,
        expression: &Expression,
        table: Option<&TableDescriptor>,
        qualifier: Option<&SqlIdentifier>,
    ) -> Result<BoundExpression, Diagnostic> {
        let scope = table
            .map(|table| ScopeTable {
                table,
                qualifier: qualifier.cloned().unwrap_or_else(|| SqlIdentifier {
                    value: table.name.clone(),
                    quoted: false,
                }),
                ordinal_base: 0,
                force_nullable: false,
            })
            .into_iter()
            .collect::<Vec<_>>();
        self.expression_scoped(expression, &scope)
    }

    fn expression_scoped(
        &mut self,
        expression: &Expression,
        scope: &[ScopeTable<'_>],
    ) -> Result<BoundExpression, Diagnostic> {
        match &expression.kind {
            ExpressionKind::Literal(literal) => bind_literal(literal, expression.span),
            ExpressionKind::Parameter(parameter) => {
                let slot = match parameter {
                    Parameter::Anonymous => {
                        self.anonymous_parameter = self
                            .anonymous_parameter
                            .checked_add(1)
                            .ok_or_else(|| type_error(expression.span, "too many parameters"))?;
                        self.anonymous_parameter
                    }
                    Parameter::Indexed(slot) => *slot,
                };
                Ok(BoundExpression {
                    kind: BoundExpressionKind::Parameter(slot),
                    data_type: BoundType {
                        logical_type: None,
                        nullable: true,
                    },
                    span: expression.span,
                })
            }
            ExpressionKind::Column {
                qualifier: authored_qualifier,
                name,
            } => Self::scoped_column(authored_qualifier.as_ref(), name, expression.span, scope),
            ExpressionKind::Unary {
                operator,
                expression: operand,
            } => {
                let operand = self.expression_scoped(operand, scope)?;
                bind_unary(*operator, operand, expression.span)
            }
            ExpressionKind::Binary {
                left,
                operator,
                right,
            } => {
                let left = self.expression_scoped(left, scope)?;
                let right = self.expression_scoped(right, scope)?;
                bind_binary(left, *operator, right, expression.span)
            }
            ExpressionKind::IsNull {
                expression: operand,
                negated,
            } => Ok(BoundExpression {
                kind: BoundExpressionKind::IsNull {
                    expression: Box::new(self.expression_scoped(operand, scope)?),
                    negated: *negated,
                },
                data_type: concrete(LogicalType::Boolean, false),
                span: expression.span,
            }),
            ExpressionKind::Cast {
                expression: operand,
                type_name,
            } => {
                let operand = self.expression_scoped(operand, scope)?;
                let target = bind_logical_type(type_name)?;
                if operand
                    .data_type
                    .logical_type
                    .is_some_and(|source| !cast_supported(source, target))
                {
                    return Err(type_error(
                        expression.span,
                        "cast is not supported for the source and target types",
                    ));
                }
                Ok(BoundExpression {
                    data_type: concrete(target, operand.data_type.nullable),
                    kind: BoundExpressionKind::Cast {
                        expression: Box::new(operand),
                        target,
                    },
                    span: expression.span,
                })
            }
            ExpressionKind::Function { name, arguments } => {
                self.function_call(name, arguments, scope, expression.span)
            }
            ExpressionKind::Wildcard => Err(Diagnostic::bind(
                "SQL0203",
                expression.span,
                "wildcard is valid only as a complete projection item",
            )),
        }
    }

    fn function_call(
        &mut self,
        name: &Spanned<SqlIdentifier>,
        arguments: &[Expression],
        scope: &[ScopeTable<'_>],
        span: Span,
    ) -> Result<BoundExpression, Diagnostic> {
        let normalized = (!name.value.quoted).then(|| name.value.value.to_ascii_uppercase());
        if matches!(normalized.as_deref(), Some("COUNT" | "SUM" | "MIN" | "MAX")) {
            return self.aggregate(name, arguments, scope, span);
        }
        let function = match normalized.as_deref() {
            Some("ABS") => ScalarFunction::Abs,
            Some("LENGTH") => ScalarFunction::Length,
            Some("LOWER") => ScalarFunction::Lower,
            Some("UPPER") => ScalarFunction::Upper,
            _ => {
                return Err(Diagnostic::bind(
                    "SQL0209",
                    name.span,
                    format!("function '{}' is not supported", name.value.value),
                ))
            }
        };
        if arguments.len() != 1 {
            return Err(Diagnostic::bind(
                "SQL0209",
                span,
                format!(
                    "{} requires exactly one argument",
                    scalar_function_metadata(function).name
                ),
            ));
        }
        let argument = self.expression_scoped(&arguments[0], scope)?;
        if contains_aggregate(&argument) {
            return Err(Diagnostic::bind(
                "SQL0209",
                argument.span,
                "aggregate must be a complete SELECT item",
            ));
        }
        let logical_type =
            match function {
                ScalarFunction::Abs => {
                    if !argument.data_type.logical_type.map_or(true, is_numeric) {
                        return Err(type_error(span, "ABS requires a numeric argument"));
                    }
                    argument.data_type.logical_type
                }
                ScalarFunction::Length => {
                    if argument.data_type.logical_type.is_some_and(|value| {
                        !matches!(value, LogicalType::Text | LogicalType::Blob)
                    }) {
                        return Err(type_error(span, "LENGTH requires TEXT or BLOB"));
                    }
                    Some(LogicalType::UInt64)
                }
                ScalarFunction::Lower | ScalarFunction::Upper => {
                    require_type(&argument, LogicalType::Text, "case conversion argument")?;
                    Some(LogicalType::Text)
                }
            };
        let nullable = argument.data_type.nullable;
        Ok(BoundExpression {
            kind: BoundExpressionKind::ScalarFunction {
                function,
                arguments: vec![argument],
            },
            data_type: BoundType {
                logical_type,
                nullable,
            },
            span,
        })
    }

    fn scoped_column(
        authored_qualifier: Option<&Spanned<SqlIdentifier>>,
        name: &Spanned<SqlIdentifier>,
        span: Span,
        scope: &[ScopeTable<'_>],
    ) -> Result<BoundExpression, Diagnostic> {
        if scope.is_empty() {
            return Err(Diagnostic::bind(
                "SQL0201",
                name.span,
                "column reference has no table input",
            ));
        }
        if let Some(authored) = authored_qualifier {
            let entry = scope
                .iter()
                .find(|entry| names_match(&authored.value, &entry.qualifier))
                .ok_or_else(|| {
                    Diagnostic::bind(
                        "SQL0204",
                        authored.span,
                        format!("unknown table qualifier '{}'", authored.value.value),
                    )
                })?;
            let column = resolve_column(entry.table, &name.value).ok_or_else(|| {
                Diagnostic::bind(
                    "SQL0202",
                    name.span,
                    format!("column '{}' does not exist", name.value.value),
                )
            })?;
            return Ok(bound_column_at(
                entry.table,
                column,
                entry.ordinal_base,
                entry.force_nullable,
                span,
            ));
        }
        let matches = scope
            .iter()
            .filter_map(|entry| {
                resolve_column(entry.table, &name.value).map(|column| (entry, column))
            })
            .collect::<Vec<_>>();
        let [(entry, column)] = matches.as_slice() else {
            if matches.is_empty() {
                return Err(Diagnostic::bind(
                    "SQL0202",
                    name.span,
                    format!("column '{}' does not exist", name.value.value),
                ));
            }
            return Err(Diagnostic::bind(
                "SQL0211",
                name.span,
                format!("column '{}' is ambiguous", name.value.value),
            ));
        };
        Ok(bound_column_at(
            entry.table,
            column,
            entry.ordinal_base,
            entry.force_nullable,
            span,
        ))
    }

    fn aggregate(
        &mut self,
        name: &Spanned<SqlIdentifier>,
        arguments: &[Expression],
        scope: &[ScopeTable<'_>],
        span: Span,
    ) -> Result<BoundExpression, Diagnostic> {
        if name.value.quoted {
            return Err(Diagnostic::bind(
                "SQL0209",
                name.span,
                "quoted aggregate function names are not supported",
            ));
        }
        let function = match name.value.value.to_ascii_uppercase().as_str() {
            "COUNT" => AggregateFunction::Count,
            "SUM" => AggregateFunction::Sum,
            "MIN" => AggregateFunction::Min,
            "MAX" => AggregateFunction::Max,
            _ => {
                return Err(Diagnostic::bind(
                    "SQL0209",
                    name.span,
                    format!("function '{}' is not supported", name.value.value),
                ))
            }
        };
        if arguments.len() != 1 {
            return Err(Diagnostic::bind(
                "SQL0209",
                span,
                "aggregate requires exactly one argument",
            ));
        }
        let wildcard = matches!(arguments[0].kind, ExpressionKind::Wildcard);
        if wildcard && function != AggregateFunction::Count {
            return Err(Diagnostic::bind(
                "SQL0209",
                arguments[0].span,
                "only COUNT accepts a wildcard argument",
            ));
        }
        let argument = if wildcard {
            None
        } else {
            let argument = self.expression_scoped(&arguments[0], scope)?;
            if contains_aggregate(&argument) {
                return Err(Diagnostic::bind(
                    "SQL0209",
                    argument.span,
                    "nested aggregates are not supported",
                ));
            }
            Some(Box::new(argument))
        };
        let data_type = match function {
            AggregateFunction::Count => concrete(LogicalType::UInt64, false),
            AggregateFunction::Sum => {
                let argument = argument.as_ref().expect("SUM has one argument");
                let Some(logical_type) = argument.data_type.logical_type else {
                    return Err(type_error(span, "SUM requires a numeric argument"));
                };
                if !is_numeric(logical_type) {
                    return Err(type_error(span, "SUM requires a numeric argument"));
                }
                concrete(logical_type, true)
            }
            AggregateFunction::Min | AggregateFunction::Max => {
                let argument = argument.as_ref().expect("MIN/MAX have one argument");
                BoundType {
                    logical_type: argument.data_type.logical_type,
                    nullable: true,
                }
            }
        };
        Ok(BoundExpression {
            kind: BoundExpressionKind::Aggregate {
                function,
                expression: argument,
            },
            data_type,
            span,
        })
    }

    fn resolve_table(
        &self,
        name: &SqlIdentifier,
        span: Span,
    ) -> Result<&'a TableDescriptor, Diagnostic> {
        let table = self.lookup_table(name);
        table.ok_or_else(|| {
            Diagnostic::bind(
                "SQL0201",
                span,
                format!("table '{}' does not exist", name.value),
            )
        })
    }

    fn lookup_table(&self, name: &SqlIdentifier) -> Option<&'a TableDescriptor> {
        if name.quoted {
            self.catalog
                .tables
                .iter()
                .find(|table| table.name == name.value)
        } else {
            self.catalog.table(&name.value)
        }
    }
}

fn bind_column_definition(column: &ColumnDefinition) -> Result<BoundColumnDefinition, Diagnostic> {
    let logical_type = bind_logical_type(&column.type_name)?;
    Ok(BoundColumnDefinition {
        name: column.name.value.value.clone(),
        logical_type,
        nullable: column.nullable,
    })
}

fn bind_logical_type(type_name: &Spanned<SqlIdentifier>) -> Result<LogicalType, Diagnostic> {
    if type_name.value.quoted {
        return Err(type_error(
            type_name.span,
            "built-in type names cannot be quoted",
        ));
    }
    Ok(match type_name.value.value.to_ascii_uppercase().as_str() {
        "BOOLEAN" | "BOOL" => LogicalType::Boolean,
        "INT64" | "BIGINT" => LogicalType::Int64,
        "UINT64" => LogicalType::UInt64,
        "FLOAT64" | "DOUBLE" => LogicalType::Float64,
        "TEXT" => LogicalType::Text,
        "BLOB" => LogicalType::Blob,
        _ => {
            return Err(type_error(
                type_name.span,
                format!("unknown SQL type '{}'", type_name.value.value),
            ));
        }
    })
}

fn validate_catalog_name(name: &str, span: Span) -> Result<(), Diagnostic> {
    if name.is_empty()
        || name.len() > 255
        || name
            .chars()
            .any(|character| character == '\0' || character.is_control())
    {
        Err(Diagnostic::bind(
            "SQL0209",
            span,
            "catalog name must contain 1 through 255 non-control UTF-8 bytes",
        ))
    } else {
        Ok(())
    }
}

fn catalog_key(identifier: &SqlIdentifier) -> String {
    identifier.value.to_ascii_lowercase()
}

fn schema_dependency(table: &TableDescriptor) -> SchemaDependency {
    SchemaDependency {
        object_id: table.object_id,
        schema_version: table.schema_version,
    }
}

fn target_column(column: &ColumnDescriptor) -> BoundTargetColumn {
    BoundTargetColumn {
        column_id: column.column_id,
        ordinal: column.ordinal,
        logical_type: column.logical_type,
        nullable: column.nullable,
    }
}

fn require_assignment(
    target: &BoundTargetColumn,
    value: &BoundExpression,
) -> Result<(), Diagnostic> {
    if !target.nullable && matches!(value.kind, BoundExpressionKind::Literal(Literal::Null)) {
        return Err(Diagnostic::bind(
            "SQL0210",
            value.span,
            "NULL cannot be assigned to a NOT NULL column",
        ));
    }
    if value
        .data_type
        .logical_type
        .is_some_and(|actual| actual != target.logical_type)
    {
        return Err(type_error(
            value.span,
            "assignment type does not match the target column",
        ));
    }
    Ok(())
}

fn bind_literal(literal: &Literal, span: Span) -> Result<BoundExpression, Diagnostic> {
    let data_type = match literal {
        Literal::Null => BoundType {
            logical_type: None,
            nullable: true,
        },
        Literal::Boolean(_) => concrete(LogicalType::Boolean, false),
        Literal::String(_) => concrete(LogicalType::Text, false),
        Literal::Number(number)
            if number.contains('.') || number.contains('e') || number.contains('E') =>
        {
            let value = number
                .parse::<f64>()
                .map_err(|_| type_error(span, "numeric literal is out of range"))?;
            if !value.is_finite() {
                return Err(type_error(span, "numeric literal is out of range"));
            }
            concrete(LogicalType::Float64, false)
        }
        Literal::Number(number) => {
            if number.parse::<i64>().is_ok() {
                concrete(LogicalType::Int64, false)
            } else if number.parse::<u64>().is_ok() {
                concrete(LogicalType::UInt64, false)
            } else {
                return Err(type_error(span, "integer literal is out of range"));
            }
        }
    };
    Ok(BoundExpression {
        kind: BoundExpressionKind::Literal(literal.clone()),
        data_type,
        span,
    })
}

fn bind_unary(
    operator: UnaryOperator,
    operand: BoundExpression,
    span: Span,
) -> Result<BoundExpression, Diagnostic> {
    match operator {
        UnaryOperator::Not => require_type(&operand, LogicalType::Boolean, "NOT operand")?,
        UnaryOperator::Plus | UnaryOperator::Minus
            if !operand.data_type.logical_type.map_or(true, is_numeric) =>
        {
            return Err(type_error(span, "numeric unary operator requires a number"));
        }
        _ => {}
    }
    let data_type = operand.data_type;
    Ok(BoundExpression {
        kind: BoundExpressionKind::Unary {
            operator,
            expression: Box::new(operand),
        },
        data_type,
        span,
    })
}

fn bind_binary(
    left: BoundExpression,
    operator: BinaryOperator,
    right: BoundExpression,
    span: Span,
) -> Result<BoundExpression, Diagnostic> {
    let nullable = left.data_type.nullable || right.data_type.nullable;
    let logical_type = match operator {
        BinaryOperator::Or | BinaryOperator::And => {
            require_type(&left, LogicalType::Boolean, "Boolean operand")?;
            require_type(&right, LogicalType::Boolean, "Boolean operand")?;
            Some(LogicalType::Boolean)
        }
        BinaryOperator::Equal
        | BinaryOperator::NotEqual
        | BinaryOperator::Less
        | BinaryOperator::LessEqual
        | BinaryOperator::Greater
        | BinaryOperator::GreaterEqual => {
            compatible_types(&left, &right, span)?;
            Some(LogicalType::Boolean)
        }
        BinaryOperator::Concatenate => {
            require_type(&left, LogicalType::Text, "concatenation operand")?;
            require_type(&right, LogicalType::Text, "concatenation operand")?;
            Some(LogicalType::Text)
        }
        BinaryOperator::Add
        | BinaryOperator::Subtract
        | BinaryOperator::Multiply
        | BinaryOperator::Divide
        | BinaryOperator::Remainder => numeric_result(&left, &right, span)?,
    };
    Ok(BoundExpression {
        kind: BoundExpressionKind::Binary {
            left: Box::new(left),
            operator,
            right: Box::new(right),
        },
        data_type: BoundType {
            logical_type,
            nullable,
        },
        span,
    })
}

fn numeric_result(
    left: &BoundExpression,
    right: &BoundExpression,
    span: Span,
) -> Result<Option<LogicalType>, Diagnostic> {
    let left_type = left.data_type.logical_type;
    let right_type = right.data_type.logical_type;
    if left_type.is_some_and(|value| !is_numeric(value))
        || right_type.is_some_and(|value| !is_numeric(value))
    {
        return Err(type_error(span, "arithmetic requires numeric operands"));
    }
    match (left_type, right_type) {
        (Some(LogicalType::Int64), Some(LogicalType::UInt64))
        | (Some(LogicalType::UInt64), Some(LogicalType::Int64)) => Err(type_error(
            span,
            "mixed signed/unsigned arithmetic requires an explicit cast",
        )),
        (Some(LogicalType::Float64), _) | (_, Some(LogicalType::Float64)) => {
            Ok(Some(LogicalType::Float64))
        }
        (Some(left), Some(_)) => Ok(Some(left)),
        (Some(value), None) | (None, Some(value)) => Ok(Some(value)),
        (None, None) => Ok(None),
    }
}

fn compatible_types(
    left: &BoundExpression,
    right: &BoundExpression,
    span: Span,
) -> Result<(), Diagnostic> {
    match (left.data_type.logical_type, right.data_type.logical_type) {
        (None, _) | (_, None) => Ok(()),
        (Some(left), Some(right)) if left == right => Ok(()),
        (Some(left), Some(right)) if is_numeric(left) && is_numeric(right) => {
            if matches!(
                (left, right),
                (LogicalType::Int64, LogicalType::UInt64)
                    | (LogicalType::UInt64, LogicalType::Int64)
            ) {
                Err(type_error(
                    span,
                    "signed/unsigned comparison requires an explicit cast",
                ))
            } else {
                Ok(())
            }
        }
        _ => Err(type_error(span, "incompatible comparison operands")),
    }
}

fn require_type(
    expression: &BoundExpression,
    expected: LogicalType,
    context: &str,
) -> Result<(), Diagnostic> {
    if expression
        .data_type
        .logical_type
        .is_some_and(|actual| actual != expected)
    {
        Err(type_error(
            expression.span,
            format!("{context} has an incompatible type"),
        ))
    } else {
        Ok(())
    }
}

fn finite_f64(value: &Spanned<String>, label: &str) -> Result<f64, Diagnostic> {
    value
        .value
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| {
            Diagnostic::bind(
                "SQL0212",
                value.span,
                format!("{label} must be a finite numeric literal"),
            )
        })
}

fn bounded_usize(value: &Spanned<String>, label: &str) -> Result<usize, Diagnostic> {
    value
        .value
        .parse::<usize>()
        .ok()
        .filter(|value| *value != 0 && *value <= MAX_CANDIDATES)
        .ok_or_else(|| {
            Diagnostic::bind(
                "SQL0212",
                value.span,
                format!("{label} must be an integer in 1..={MAX_CANDIDATES}"),
            )
        })
}

fn positive_select_limit(limit: Option<&Expression>, span: Span) -> Result<usize, Diagnostic> {
    let Some(Expression {
        kind: ExpressionKind::Literal(Literal::Number(value)),
        span: limit_span,
    }) = limit
    else {
        return Err(Diagnostic::bind(
            "SQL0212",
            span,
            "SEARCH HYBRID requires a positive literal LIMIT",
        ));
    };
    value
        .parse::<usize>()
        .ok()
        .filter(|value| *value != 0 && *value <= MAX_CANDIDATES)
        .ok_or_else(|| {
            Diagnostic::bind(
                "SQL0212",
                *limit_span,
                format!("hybrid LIMIT must be in 1..={MAX_CANDIDATES}"),
            )
        })
}

fn bound_column(table: &TableDescriptor, column: &ColumnDescriptor, span: Span) -> BoundExpression {
    bound_column_at(table, column, 0, false, span)
}

fn scope_width(scope: &[ScopeTable<'_>], span: Span) -> Result<u32, Diagnostic> {
    scope.last().map_or(Ok(0), |entry| {
        u32::try_from(entry.table.columns.len())
            .ok()
            .and_then(|width| entry.ordinal_base.checked_add(width))
            .ok_or_else(|| Diagnostic::bind("SQL0211", span, "joined row is too wide"))
    })
}

fn bound_column_at(
    table: &TableDescriptor,
    column: &ColumnDescriptor,
    ordinal_base: u32,
    force_nullable: bool,
    span: Span,
) -> BoundExpression {
    BoundExpression {
        kind: BoundExpressionKind::Column {
            table_id: table.object_id,
            column_id: column.column_id,
            ordinal: ordinal_base
                .checked_add(column.ordinal)
                .expect("joined row width validated while binding scope"),
        },
        data_type: concrete(column.logical_type, column.nullable || force_nullable),
        span,
    }
}

fn resolve_column<'a>(
    table: &'a TableDescriptor,
    name: &SqlIdentifier,
) -> Option<&'a ColumnDescriptor> {
    table.columns.iter().find(|column| {
        if name.quoted {
            column.name == name.value
        } else {
            column.name.eq_ignore_ascii_case(&name.value)
        }
    })
}

fn names_match(left: &SqlIdentifier, right: &SqlIdentifier) -> bool {
    if left.quoted || right.quoted {
        left.value == right.value
    } else {
        left.value.eq_ignore_ascii_case(&right.value)
    }
}

fn order_alias_ordinal(
    expression: &Expression,
    projection: &[(BoundExpression, Option<String>)],
) -> Result<Option<usize>, Diagnostic> {
    let ExpressionKind::Column {
        qualifier: None,
        name,
    } = &expression.kind
    else {
        return Ok(None);
    };
    let matches = projection
        .iter()
        .enumerate()
        .filter(|(_, (_, alias))| {
            alias.as_ref().is_some_and(|alias| {
                if name.value.quoted {
                    name.value.value == *alias
                } else {
                    name.value.value.eq_ignore_ascii_case(alias)
                }
            })
        })
        .map(|(ordinal, _)| ordinal)
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [] => Ok(None),
        [ordinal] => Ok(Some(*ordinal)),
        _ => Err(Diagnostic::bind(
            "SQL0208",
            expression.span,
            format!("ORDER BY alias '{}' is ambiguous", name.value.value),
        )),
    }
}

pub(crate) fn same_bound_expression(left: &BoundExpression, right: &BoundExpression) -> bool {
    if left.data_type != right.data_type {
        return false;
    }
    match (&left.kind, &right.kind) {
        (BoundExpressionKind::Literal(left), BoundExpressionKind::Literal(right)) => left == right,
        (BoundExpressionKind::Parameter(left), BoundExpressionKind::Parameter(right)) => {
            left == right
        }
        (
            BoundExpressionKind::Column {
                table_id: left_table,
                column_id: left_column,
                ordinal: left_ordinal,
            },
            BoundExpressionKind::Column {
                table_id: right_table,
                column_id: right_column,
                ordinal: right_ordinal,
            },
        ) => {
            left_table == right_table
                && left_column == right_column
                && left_ordinal == right_ordinal
        }
        (
            BoundExpressionKind::AggregateOutput {
                ordinal: left_ordinal,
            },
            BoundExpressionKind::AggregateOutput {
                ordinal: right_ordinal,
            },
        ) => left_ordinal == right_ordinal,
        (
            BoundExpressionKind::Unary {
                operator: left_operator,
                expression: left,
            },
            BoundExpressionKind::Unary {
                operator: right_operator,
                expression: right,
            },
        ) => left_operator == right_operator && same_bound_expression(left, right),
        (
            BoundExpressionKind::Binary {
                left: left_left,
                operator: left_operator,
                right: left_right,
            },
            BoundExpressionKind::Binary {
                left: right_left,
                operator: right_operator,
                right: right_right,
            },
        ) => {
            left_operator == right_operator
                && same_bound_expression(left_left, right_left)
                && same_bound_expression(left_right, right_right)
        }
        (
            BoundExpressionKind::IsNull {
                expression: left,
                negated: left_negated,
            },
            BoundExpressionKind::IsNull {
                expression: right,
                negated: right_negated,
            },
        ) => left_negated == right_negated && same_bound_expression(left, right),
        (
            BoundExpressionKind::Cast {
                expression: left,
                target: left_target,
            },
            BoundExpressionKind::Cast {
                expression: right,
                target: right_target,
            },
        ) => left_target == right_target && same_bound_expression(left, right),
        (
            BoundExpressionKind::ScalarFunction {
                function: left_function,
                arguments: left,
            },
            BoundExpressionKind::ScalarFunction {
                function: right_function,
                arguments: right,
            },
        ) => left_function == right_function && same_bound_expressions(left, right),
        (
            BoundExpressionKind::Aggregate {
                function: left_function,
                expression: left,
            },
            BoundExpressionKind::Aggregate {
                function: right_function,
                expression: right,
            },
        ) => same_bound_aggregate(*left_function, left, *right_function, right),
        _ => false,
    }
}

fn same_bound_aggregate(
    left_function: AggregateFunction,
    left: &Option<Box<BoundExpression>>,
    right_function: AggregateFunction,
    right: &Option<Box<BoundExpression>>,
) -> bool {
    left_function == right_function
        && match (left, right) {
            (Some(left), Some(right)) => same_bound_expression(left, right),
            (None, None) => true,
            _ => false,
        }
}

fn same_bound_expressions(left: &[BoundExpression], right: &[BoundExpression]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| same_bound_expression(left, right))
}

fn validate_aggregate_query(
    projection: &[(BoundExpression, Option<String>)],
    group_by: &[BoundExpression],
    having: Option<&BoundExpression>,
) -> Result<(), Diagnostic> {
    let aggregate_query = !group_by.is_empty()
        || having.is_some()
        || projection
            .iter()
            .any(|(expression, _)| contains_aggregate(expression));
    if !aggregate_query {
        return Ok(());
    }
    for (expression, _) in projection {
        validate_grouped_expression(expression, group_by)?;
    }
    if let Some(having) = having {
        validate_grouped_expression(having, group_by)?;
    }
    Ok(())
}

fn validate_grouped_expression(
    expression: &BoundExpression,
    group_by: &[BoundExpression],
) -> Result<(), Diagnostic> {
    if group_by
        .iter()
        .any(|group| same_bound_expression(group, expression))
        || matches!(expression.kind, BoundExpressionKind::Aggregate { .. })
    {
        return Ok(());
    }
    let invalid_column = || {
        Diagnostic::bind(
            "SQL0209",
            expression.span,
            "non-aggregate column must appear in GROUP BY",
        )
    };
    match &expression.kind {
        BoundExpressionKind::Column { .. } => Err(invalid_column()),
        BoundExpressionKind::Unary { expression, .. }
        | BoundExpressionKind::IsNull { expression, .. }
        | BoundExpressionKind::Cast { expression, .. } => {
            validate_grouped_expression(expression, group_by)
        }
        BoundExpressionKind::Binary { left, right, .. } => {
            validate_grouped_expression(left, group_by)?;
            validate_grouped_expression(right, group_by)
        }
        BoundExpressionKind::ScalarFunction { arguments, .. } => {
            for argument in arguments {
                validate_grouped_expression(argument, group_by)?;
            }
            Ok(())
        }
        BoundExpressionKind::Literal(_)
        | BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::AggregateOutput { .. }
        | BoundExpressionKind::Aggregate { .. } => Ok(()),
    }
}

pub(crate) fn contains_aggregate(expression: &BoundExpression) -> bool {
    match &expression.kind {
        BoundExpressionKind::Aggregate { .. } => true,
        BoundExpressionKind::Unary { expression, .. }
        | BoundExpressionKind::IsNull { expression, .. }
        | BoundExpressionKind::Cast { expression, .. } => contains_aggregate(expression),
        BoundExpressionKind::Binary { left, right, .. } => {
            contains_aggregate(left) || contains_aggregate(right)
        }
        BoundExpressionKind::ScalarFunction { arguments, .. } => {
            arguments.iter().any(contains_aggregate)
        }
        BoundExpressionKind::Literal(_)
        | BoundExpressionKind::Parameter(_)
        | BoundExpressionKind::Column { .. }
        | BoundExpressionKind::AggregateOutput { .. } => false,
    }
}

fn contains_aggregate_syntax(expression: &Expression) -> bool {
    match &expression.kind {
        ExpressionKind::Function { name, arguments } => {
            matches!(
                name.value.value.to_ascii_uppercase().as_str(),
                "COUNT" | "SUM" | "MIN" | "MAX"
            ) || arguments.iter().any(contains_aggregate_syntax)
        }
        ExpressionKind::Unary { expression, .. }
        | ExpressionKind::IsNull { expression, .. }
        | ExpressionKind::Cast { expression, .. } => contains_aggregate_syntax(expression),
        ExpressionKind::Binary { left, right, .. } => {
            contains_aggregate_syntax(left) || contains_aggregate_syntax(right)
        }
        ExpressionKind::Literal(_)
        | ExpressionKind::Parameter(_)
        | ExpressionKind::Column { .. }
        | ExpressionKind::Wildcard => false,
    }
}

const fn concrete(logical_type: LogicalType, nullable: bool) -> BoundType {
    BoundType {
        logical_type: Some(logical_type),
        nullable,
    }
}

const fn is_numeric(logical_type: LogicalType) -> bool {
    matches!(
        logical_type,
        LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Float64
    )
}

fn cast_supported(source: LogicalType, target: LogicalType) -> bool {
    source == target
        || matches!(
            (source, target),
            (
                LogicalType::Int64 | LogicalType::UInt64,
                LogicalType::Int64 | LogicalType::UInt64 | LogicalType::Float64 | LogicalType::Text
            ) | (
                LogicalType::Float64,
                LogicalType::Float64 | LogicalType::Text
            ) | (
                LogicalType::Text,
                LogicalType::Boolean
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Float64
                    | LogicalType::Text
            ) | (
                LogicalType::Boolean,
                LogicalType::Boolean | LogicalType::Text
            )
        )
}

fn type_error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::bind("SQL0205", span, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;
    use coheryn_catalog::{ObjectKind, OwnedObject};
    use coheryn_page::PageId;

    fn catalog() -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        SystemCatalogSnapshot {
            generation: 7,
            next_object_id: 2,
            next_column_id: 3,
            objects: vec![OwnedObject {
                object_id: table_id,
                kind: ObjectKind::Table,
                root: PageId(20),
                pages: vec![PageId(20)],
            }],
            tables: vec![TableDescriptor {
                object_id: table_id,
                schema_version: 4,
                name: "Documents".into(),
                row_directory_root: PageId(20),
                columns: vec![
                    ColumnDescriptor {
                        column_id: ColumnId::new(1).unwrap(),
                        ordinal: 0,
                        name: "Body".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                    ColumnDescriptor {
                        column_id: ColumnId::new(2).unwrap(),
                        ordinal: 1,
                        name: "Count".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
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

    fn join_catalog() -> SystemCatalogSnapshot {
        let mut catalog = catalog();
        let table_id = ObjectId::new(2).unwrap();
        catalog.next_object_id = 3;
        catalog.next_column_id = 5;
        catalog.objects.push(OwnedObject {
            object_id: table_id,
            kind: ObjectKind::Table,
            root: PageId(21),
            pages: vec![PageId(21)],
        });
        catalog.tables.push(TableDescriptor {
            object_id: table_id,
            schema_version: 2,
            name: "Counts".into(),
            row_directory_root: PageId(21),
            columns: vec![
                ColumnDescriptor {
                    column_id: ColumnId::new(3).unwrap(),
                    ordinal: 0,
                    name: "Count".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                },
                ColumnDescriptor {
                    column_id: ColumnId::new(4).unwrap(),
                    ordinal: 1,
                    name: "Label".into(),
                    logical_type: LogicalType::Text,
                    nullable: false,
                },
            ],
        });
        catalog
    }

    fn hybrid_catalog() -> SystemCatalogSnapshot {
        let mut catalog = catalog();
        let vector_type = VectorType::new(
            VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([3; 32]).unwrap(),
        )
        .unwrap();
        catalog.next_column_id = 4;
        catalog.tables[0].columns.push(ColumnDescriptor {
            column_id: ColumnId::new(3).unwrap(),
            ordinal: 2,
            name: "Embedding".into(),
            logical_type: LogicalType::Vector(vector_type),
            nullable: false,
        });
        catalog
    }

    #[test]
    fn binds_ids_types_wildcards_and_schema_dependencies() {
        let catalog = catalog();
        let statement = parse(
            "SELECT *, count + 2 AS next FROM documents AS d \
             WHERE d.body IS NOT NULL AND count > $1 \
             ORDER BY next DESC, body NULLS FIRST LIMIT 10",
        )
        .unwrap();
        let bound = bind(&statement, &catalog).unwrap();
        assert_eq!(bound.catalog_generation, 7);
        assert_eq!(
            bound.dependencies,
            vec![SchemaDependency {
                object_id: ObjectId::new(1).unwrap(),
                schema_version: 4
            }]
        );
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected bound select")
        };
        assert_eq!(select.projection.len(), 3);
        assert_eq!(
            select.projection[0].0.data_type.logical_type,
            Some(LogicalType::Text)
        );
        assert_eq!(select.projection[2].1.as_deref(), Some("next"));
        assert_eq!(select.order_by.len(), 2);
        assert_eq!(select.order_by[0].ordinal, 2);
        assert_eq!(select.order_by[1].ordinal, 0);
        assert_eq!(
            select.filter.unwrap().data_type.logical_type,
            Some(LogicalType::Boolean)
        );
    }

    #[test]
    fn binds_hybrid_search_to_stable_columns_and_validated_vector_shape() {
        let catalog = hybrid_catalog();
        let statement = parse(
            "SELECT body FROM documents SEARCH HYBRID (\
             TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
             VECTOR_QUERY = (0.1, 0.2), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
             CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60) LIMIT 5",
        )
        .unwrap();
        let bound = bind(&statement, &catalog).unwrap();
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected SELECT");
        };
        let hybrid = select.hybrid_search.unwrap();
        assert_eq!(hybrid.table_id, ObjectId::new(1).unwrap());
        assert_eq!(hybrid.text_column_id, ColumnId::new(1).unwrap());
        assert_eq!(hybrid.vector_column_id, ColumnId::new(3).unwrap());
        assert_eq!(hybrid.vector_query.dimensions(), 2);
        assert_eq!(hybrid.k, 5);
        assert_eq!(hybrid.candidate_depth, 20);
        assert_eq!(hybrid.ef_search, 64);

        for sql in [
            "SELECT body FROM documents SEARCH HYBRID (TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', VECTOR_QUERY = (0.1), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60) LIMIT 5",
            "SELECT body FROM documents SEARCH HYBRID (TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', VECTOR_QUERY = (0.1, 0.2), TEXT_WEIGHT = 0, VECTOR_WEIGHT = 0, CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60) LIMIT 5",
            "SELECT body FROM documents SEARCH HYBRID (TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', VECTOR_QUERY = (0.1, 0.2), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60)",
        ] {
            assert_eq!(bind(&parse(sql).unwrap(), &catalog).unwrap_err().stage, crate::SqlStage::Bind);
        }
    }

    #[test]
    fn explain_preserves_dependencies_and_rejects_transaction_control() {
        let catalog = catalog();
        let bound = bind(
            &parse("EXPLAIN ANALYZE SELECT body FROM documents").unwrap(),
            &catalog,
        )
        .unwrap();
        assert_eq!(bound.dependencies.len(), 1);
        let BoundStatementKind::Explain(explain) = bound.kind else {
            panic!("expected bound explain");
        };
        assert!(explain.analyze);
        assert!(matches!(
            explain.statement.kind,
            BoundStatementKind::Select(_)
        ));

        let error = bind(&parse("EXPLAIN BEGIN").unwrap(), &catalog).unwrap_err();
        assert_eq!(error.code, "SQL0224");
    }

    #[test]
    fn binds_grouped_and_scalar_aggregates_with_sql_nullability() {
        let catalog = catalog();
        let bound = bind(
            &parse(
                "SELECT body, COUNT(*), COUNT(body), SUM(count), MIN(count), MAX(count) \
                 FROM documents GROUP BY body ORDER BY body",
            )
            .unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected select")
        };
        assert_eq!(select.group_by.len(), 1);
        assert_eq!(select.projection.len(), 6);
        assert_eq!(
            select.projection[1].0.data_type,
            concrete(LogicalType::UInt64, false)
        );
        assert_eq!(
            select.projection[3].0.data_type,
            concrete(LogicalType::Int64, true)
        );
        assert!(matches!(
            select.projection[1].0.kind,
            BoundExpressionKind::Aggregate {
                function: AggregateFunction::Count,
                expression: None
            }
        ));
    }

    #[test]
    fn binds_having_and_composed_aggregate_expressions() {
        let catalog = catalog();
        let bound = bind(
            &parse(
                "SELECT LOWER(body), SUM(count) + 1, CAST(COUNT(*) AS INT64) + 1 \
                 FROM documents GROUP BY body HAVING SUM(count) > 1",
            )
            .unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected select");
        };
        assert_eq!(select.group_by.len(), 1);
        assert!(select.having.is_some());
        assert!(contains_aggregate(&select.projection[1].0));
        assert_eq!(
            select.projection[1].0.data_type,
            concrete(LogicalType::Int64, true)
        );
        assert_eq!(
            select.projection[2].0.data_type,
            concrete(LogicalType::Int64, false)
        );
    }

    #[test]
    fn binds_join_scopes_dependencies_and_concatenated_ordinals() {
        let catalog = join_catalog();
        let bound = bind(
            &parse(
                "SELECT d.body, c.label FROM documents AS d \
                 JOIN counts AS c ON d.count = c.count ORDER BY c.label",
            )
            .unwrap(),
            &catalog,
        )
        .unwrap();
        assert_eq!(bound.dependencies.len(), 2);
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected select")
        };
        assert_eq!(select.table_ids.len(), 2);
        assert_eq!(select.joins.len(), 1);
        let BoundExpressionKind::Column { ordinal, .. } = select.projection[1].0.kind else {
            panic!("expected joined column")
        };
        assert_eq!(ordinal, 3);
        assert_eq!(select.order_by[0].ordinal, 1);
    }

    #[test]
    fn binds_outer_join_nullability_and_semi_anti_visibility() {
        let catalog = join_catalog();
        for (kind, left_nullable, right_nullable) in [
            ("LEFT JOIN", false, true),
            ("RIGHT JOIN", true, false),
            ("FULL JOIN", true, true),
        ] {
            let sql = format!(
                "SELECT d.count, c.label FROM documents d {kind} counts c ON d.count = c.count"
            );
            let BoundStatementKind::Select(select) =
                bind(&parse(&sql).unwrap(), &catalog).unwrap().kind
            else {
                panic!("expected select");
            };
            assert_eq!(select.projection[0].0.data_type.nullable, left_nullable);
            assert_eq!(select.projection[1].0.data_type.nullable, right_nullable);
        }

        for (kind, expected) in [
            ("LEFT SEMI JOIN", JoinKind::LeftSemi),
            ("LEFT ANTI JOIN", JoinKind::LeftAnti),
        ] {
            let sql =
                format!("SELECT d.body FROM documents d {kind} counts c ON d.count = c.count");
            let bound = bind(&parse(&sql).unwrap(), &catalog).unwrap();
            assert_eq!(bound.dependencies.len(), 2);
            let BoundStatementKind::Select(select) = bound.kind else {
                panic!("expected select");
            };
            assert_eq!(select.joins[0].kind, expected);
            assert_eq!(select.projection.len(), 1);

            let hidden =
                format!("SELECT c.label FROM documents d {kind} counts c ON d.count = c.count");
            assert_eq!(
                bind(&parse(&hidden).unwrap(), &catalog).unwrap_err().code,
                "SQL0204"
            );
        }
    }

    #[test]
    fn rejects_ambiguous_or_invalid_join_scopes() {
        let catalog = join_catalog();
        for (sql, code) in [
            (
                "SELECT count FROM documents d JOIN counts c ON d.count = c.count",
                "SQL0211",
            ),
            (
                "SELECT d.body FROM documents d JOIN counts d ON d.count = d.count",
                "SQL0211",
            ),
            (
                "SELECT d.body FROM documents d JOIN counts c ON d.body",
                "SQL0205",
            ),
            (
                "SELECT d.body FROM documents d JOIN counts c ON COUNT(*) > 0",
                "SQL0211",
            ),
        ] {
            assert_eq!(
                bind(&parse(sql).unwrap(), &catalog).unwrap_err().code,
                code,
                "{sql}"
            );
        }
    }

    #[test]
    fn rejects_invalid_aggregate_shapes_and_contexts() {
        let catalog = catalog();
        for sql in [
            "SELECT body, COUNT(*) FROM documents",
            "SELECT COUNT(*) FROM documents WHERE COUNT(*) > 0",
            "SELECT COUNT(SUM(count)) FROM documents",
            "SELECT SUM(*) FROM documents",
        ] {
            assert_eq!(
                bind(&parse(sql).unwrap(), &catalog).unwrap_err().code,
                "SQL0209",
                "{sql}"
            );
        }
        assert_eq!(
            bind(&parse("SELECT SUM(body) FROM documents").unwrap(), &catalog)
                .unwrap_err()
                .code,
            "SQL0205"
        );
        for sql in [
            "SELECT COUNT(*) FROM documents HAVING body IS NOT NULL",
            "SELECT body FROM documents HAVING TRUE",
        ] {
            assert_eq!(
                bind(&parse(sql).unwrap(), &catalog).unwrap_err().code,
                "SQL0209",
                "{sql}"
            );
        }
        assert_eq!(
            bind(
                &parse("SELECT COUNT(*) FROM documents HAVING SUM(count)").unwrap(),
                &catalog,
            )
            .unwrap_err()
            .code,
            "SQL0205"
        );
    }

    #[test]
    fn binds_casts_and_registry_backed_scalar_functions() {
        let catalog = catalog();
        let bound = bind(
            &parse(
                "SELECT CAST(count AS TEXT), ABS(count), LENGTH(body), \
                 LOWER(body), UPPER(body) FROM documents",
            )
            .unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::Select(select) = bound.kind else {
            panic!("expected select")
        };
        assert_eq!(
            select.projection[0].0.data_type,
            concrete(LogicalType::Text, false)
        );
        assert_eq!(
            select.projection[1].0.data_type,
            concrete(LogicalType::Int64, false)
        );
        assert_eq!(
            select.projection[2].0.data_type,
            concrete(LogicalType::UInt64, true)
        );
        assert_eq!(
            scalar_function_metadata(ScalarFunction::Abs),
            ScalarFunctionMetadata {
                name: "ABS",
                volatility: FunctionVolatility::Immutable,
                may_error: true,
            }
        );
        assert!(!scalar_function_metadata(ScalarFunction::Lower).may_error);
    }

    #[test]
    fn rejects_invalid_cast_targets_and_scalar_signatures() {
        let catalog = catalog();
        for (sql, code) in [
            ("SELECT CAST(count AS UNKNOWN) FROM documents", "SQL0205"),
            ("SELECT CAST(body AS BLOB) FROM documents", "SQL0205"),
            ("SELECT LENGTH(count) FROM documents", "SQL0205"),
            ("SELECT LOWER(count) FROM documents", "SQL0205"),
            ("SELECT ABS(body) FROM documents", "SQL0205"),
            ("SELECT UPPER() FROM documents", "SQL0209"),
        ] {
            assert_eq!(
                bind(&parse(sql).unwrap(), &catalog).unwrap_err().code,
                code,
                "{sql}"
            );
        }
    }

    #[test]
    fn binding_rejects_missing_names_qualifiers_and_invalid_types() {
        let catalog = catalog();
        assert_eq!(
            bind(&parse("SELECT x FROM documents").unwrap(), &catalog)
                .unwrap_err()
                .code,
            "SQL0202"
        );
        assert_eq!(
            bind(&parse("SELECT x.body FROM documents").unwrap(), &catalog)
                .unwrap_err()
                .code,
            "SQL0204"
        );
        assert_eq!(
            bind(
                &parse("SELECT body + count FROM documents").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0205"
        );
        assert_eq!(
            bind(&parse("SELECT 1 FROM missing").unwrap(), &catalog)
                .unwrap_err()
                .stage,
            crate::SqlStage::Bind
        );
        assert_eq!(
            bind(
                &parse("SELECT body FROM documents ORDER BY count").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0208"
        );
    }

    #[test]
    fn binds_catalog_ddl_and_dml_targets() {
        let mut catalog = catalog();
        catalog.indexes.push(coheryn_catalog::IndexDescriptor {
            object_id: ObjectId::new(2).unwrap(),
            table_id: ObjectId::new(1).unwrap(),
            name: "documents_body_idx".into(),
            root: PageId(30),
            unique: false,
            column_ids: vec![ColumnId::new(1).unwrap()],
        });
        let create = bind(
            &parse("CREATE TABLE events (id UINT64 NOT NULL, body TEXT)").unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::CreateTable(create) = create.kind else {
            panic!("expected create")
        };
        assert_eq!(create.columns[0].logical_type, LogicalType::UInt64);
        assert!(!create.columns[0].nullable);

        let create_index = bind(
            &parse("CREATE UNIQUE INDEX documents_body_uq ON documents (body)").unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::CreateIndex(create_index) = create_index.kind else {
            panic!("expected create index")
        };
        assert!(create_index.unique);
        assert_eq!(create_index.table_id, ObjectId::new(1).unwrap());
        assert_eq!(create_index.column_id, ColumnId::new(1).unwrap());

        let drop_index = bind(
            &parse("DROP INDEX IF EXISTS missing_index").unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::DropIndex(drop_index) = drop_index.kind else {
            panic!("expected drop index")
        };
        assert!(drop_index.index_id.is_none());

        let reindex = bind(&parse("REINDEX documents_body_idx").unwrap(), &catalog).unwrap();
        let BoundStatementKind::Reindex(reindex) = reindex.kind else {
            panic!("expected reindex")
        };
        assert_eq!(reindex.index_id, ObjectId::new(2).unwrap());
        assert_eq!(
            bind(&parse("REINDEX missing_index").unwrap(), &catalog)
                .unwrap_err()
                .code,
            "SQL0222"
        );

        let insert = bind(
            &parse("INSERT INTO documents (count, body) VALUES (1, 'one'), (2, 'two') RETURNING *")
                .unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::Insert(insert) = insert.kind else {
            panic!("expected insert")
        };
        assert_eq!(insert.columns[0].column_id, ColumnId::new(2).unwrap());
        assert_eq!(insert.rows.len(), 2);
        assert_eq!(insert.returning.len(), 2);

        let update = bind(
            &parse("UPDATE documents SET count = count + 1 WHERE body IS NOT NULL").unwrap(),
            &catalog,
        )
        .unwrap();
        let BoundStatementKind::Update(update) = update.kind else {
            panic!("expected update")
        };
        assert_eq!(update.assignments.len(), 1);
        assert!(update.filter.is_some());
    }

    #[test]
    fn rejects_invalid_dml_shapes_assignments_and_nulls() {
        let catalog = catalog();
        assert_eq!(
            bind(
                &parse("INSERT INTO documents (count) VALUES (1, 2)").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0208"
        );
        assert_eq!(
            bind(
                &parse("INSERT INTO documents (count) VALUES (NULL)").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0210"
        );
        assert_eq!(
            bind(
                &parse("UPDATE documents SET count = 1, COUNT = 2").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0207"
        );
        assert_eq!(
            bind(
                &parse("INSERT INTO documents (count) VALUES ('wrong')").unwrap(),
                &catalog
            )
            .unwrap_err()
            .code,
            "SQL0205"
        );
    }

    #[test]
    fn prepared_compatibility_uses_referenced_schema_versions() {
        let catalog = catalog();
        let bound = bind(&parse("SELECT body FROM documents").unwrap(), &catalog).unwrap();
        let mut unrelated_generation = catalog.clone();
        unrelated_generation.generation += 1;
        assert!(bound.is_compatible_with(&unrelated_generation));
        unrelated_generation.tables[0].schema_version += 1;
        assert!(!bound.is_compatible_with(&unrelated_generation));

        let no_op = bind(&parse("DROP TABLE IF EXISTS missing").unwrap(), &catalog).unwrap();
        assert!(no_op.dependencies.is_empty());
    }
}
