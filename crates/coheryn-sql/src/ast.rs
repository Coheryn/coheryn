use crate::{Parameter, Span, Spanned, SqlIdentifier};

/// One owned SQL statement.
#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    /// Statement meaning.
    pub kind: StatementKind,
    /// Complete source range, excluding an optional semicolon.
    pub span: Span,
}

/// Initial statement families accepted by the M3B parser.
#[derive(Clone, Debug, PartialEq)]
pub enum StatementKind {
    /// Relational query.
    Select(SelectStatement),
    /// Catalog-backed `CREATE TABLE`.
    CreateTable(CreateTableStatement),
    /// Catalog-backed `CREATE INDEX`.
    CreateIndex(CreateIndexStatement),
    /// Catalog-backed `DROP TABLE`.
    DropTable(DropTableStatement),
    /// Catalog-backed `DROP INDEX`.
    DropIndex(DropIndexStatement),
    /// Relational row insertion.
    Insert(InsertStatement),
    /// Relational row update.
    Update(UpdateStatement),
    /// Relational row deletion.
    Delete(DeleteStatement),
    /// `BEGIN` transaction control.
    Begin,
    /// `COMMIT` transaction control.
    Commit,
    /// `ROLLBACK` transaction control.
    Rollback,
    /// Governed clean checkpoint.
    Checkpoint,
    /// Governed bounded database vacuum.
    Vacuum,
    /// Durable statistics collection.
    Analyze,
    /// Atomic secondary-index rebuild.
    Reindex(ReindexStatement),
    /// Non-mutating deep integrity validation.
    IntegrityCheck,
    /// Side-effect-free plan inspection or executing plan diagnostics.
    Explain(ExplainStatement),
}

/// Owned `EXPLAIN [ANALYZE] <statement>` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct ExplainStatement {
    /// Whether the wrapped statement executes and reports actual measurements.
    pub analyze: bool,
    /// Wrapped statement, excluding a nested EXPLAIN.
    pub statement: Box<Statement>,
}

/// Owned `REINDEX <index>` representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReindexStatement {
    /// Authored index name.
    pub name: Spanned<SqlIdentifier>,
}

/// Owned `CREATE TABLE` representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CreateTableStatement {
    /// Suppress the duplicate-table error.
    pub if_not_exists: bool,
    /// Authored table name.
    pub name: Spanned<SqlIdentifier>,
    /// Ordered column definitions.
    pub columns: Vec<ColumnDefinition>,
}

/// One parsed column definition. Binding resolves `type_name` to a logical type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnDefinition {
    /// Authored column name.
    pub name: Spanned<SqlIdentifier>,
    /// Authored SQL type name.
    pub type_name: Spanned<SqlIdentifier>,
    /// Whether SQL NULL is accepted.
    pub nullable: bool,
    /// Complete definition source range.
    pub span: Span,
}

/// Owned `DROP TABLE` representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DropTableStatement {
    /// Suppress the missing-table error.
    pub if_exists: bool,
    /// Authored table name.
    pub name: Spanned<SqlIdentifier>,
}

/// Owned single-column `CREATE INDEX` representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CreateIndexStatement {
    /// Suppress the duplicate-index error.
    pub if_not_exists: bool,
    /// Enforce non-NULL key uniqueness.
    pub unique: bool,
    /// Authored index name.
    pub name: Spanned<SqlIdentifier>,
    /// Owning table name.
    pub table: Spanned<SqlIdentifier>,
    /// Single indexed column name.
    pub column: Spanned<SqlIdentifier>,
}

/// Owned `DROP INDEX` representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DropIndexStatement {
    /// Suppress the missing-index error.
    pub if_exists: bool,
    /// Authored index name.
    pub name: Spanned<SqlIdentifier>,
}

/// Owned single-table `INSERT` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct InsertStatement {
    /// Target table.
    pub table: Spanned<SqlIdentifier>,
    /// Optional explicit target columns.
    pub columns: Vec<Spanned<SqlIdentifier>>,
    /// One or more authored value rows.
    pub rows: Vec<Vec<Expression>>,
    /// Optional projected affected rows.
    pub returning: Vec<SelectItem>,
}

/// One `UPDATE ... SET` assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct Assignment {
    /// Target column.
    pub column: Spanned<SqlIdentifier>,
    /// Replacement expression.
    pub value: Expression,
    /// Complete assignment source range.
    pub span: Span,
}

/// Owned single-table `UPDATE` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct UpdateStatement {
    /// Target table.
    pub table: Spanned<SqlIdentifier>,
    /// Nonempty assignment list.
    pub assignments: Vec<Assignment>,
    /// Optional row predicate.
    pub filter: Option<Expression>,
    /// Optional projected affected rows.
    pub returning: Vec<SelectItem>,
}

/// Owned single-table `DELETE` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct DeleteStatement {
    /// Target table.
    pub table: Spanned<SqlIdentifier>,
    /// Optional row predicate.
    pub filter: Option<Expression>,
    /// Optional projected affected rows.
    pub returning: Vec<SelectItem>,
}

/// Initial owned `SELECT` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectStatement {
    /// Whether duplicate result rows are removed.
    pub distinct: bool,
    /// Ordered projection list.
    pub projection: Vec<SelectItem>,
    /// Optional first table input.
    pub from: Option<TableReference>,
    /// Chained inner joins in authored order.
    pub joins: Vec<JoinClause>,
    /// Optional native authorization-safe hybrid retrieval clause.
    pub hybrid_search: Option<HybridSearchClause>,
    /// Optional three-valued filter predicate.
    pub filter: Option<Expression>,
    /// Grouping expressions evaluated over filtered input rows.
    pub group_by: Vec<Expression>,
    /// Optional post-aggregation predicate.
    pub having: Option<Expression>,
    /// Ordered result sort keys.
    pub order_by: Vec<OrderByItem>,
    /// Optional result row bound.
    pub limit: Option<Expression>,
    /// Optional rows skipped before output.
    pub offset: Option<Expression>,
}

/// Explicit bounded native text/vector hybrid-search request.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridSearchClause {
    /// Text column resolved during binding.
    pub text_column: Spanned<SqlIdentifier>,
    /// Vector column resolved during binding.
    pub vector_column: Spanned<SqlIdentifier>,
    /// Authored full-text query.
    pub text_query: Spanned<String>,
    /// Authored finite F32 query components.
    pub vector_query: Vec<Spanned<String>>,
    /// Authored nonnegative text weight.
    pub text_weight: Spanned<String>,
    /// Authored nonnegative vector weight.
    pub vector_weight: Spanned<String>,
    /// Per-producer candidate depth.
    pub candidate_depth: Spanned<String>,
    /// Bounded HNSW breadth.
    pub ef_search: Spanned<String>,
    /// Positive reciprocal-rank denominator constant.
    pub rank_constant: Spanned<String>,
    /// Complete clause source range.
    pub span: Span,
}

/// One explicit inner join and its match predicate.
#[derive(Clone, Debug, PartialEq)]
pub struct JoinClause {
    /// Requested relational join semantics.
    pub kind: JoinKind,
    /// Right-hand table input.
    pub table: TableReference,
    /// Three-valued match predicate; only TRUE joins a row pair.
    pub predicate: Expression,
    /// Complete join source range.
    pub span: Span,
}

/// Supported explicit join semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JoinKind {
    /// Emit matching concatenated row pairs.
    Inner,
    /// Preserve unmatched left rows with a NULL-extended right side.
    LeftOuter,
    /// Preserve unmatched right rows with a NULL-extended left side.
    RightOuter,
    /// Preserve unmatched rows from both sides.
    FullOuter,
    /// Emit each left row once when any right row matches.
    LeftSemi,
    /// Emit each left row once when no right row matches.
    LeftAnti,
}

/// One projected result key used for deterministic ordering.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderByItem {
    /// Expression that must resolve to one projected result column.
    pub expression: Expression,
    /// Requested value direction.
    pub direction: SortDirection,
    /// Explicit or direction-defaulted NULL placement.
    pub null_ordering: NullOrdering,
}

/// Sort direction for one ordering key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SortDirection {
    /// Lowest non-NULL value first.
    Ascending,
    /// Highest non-NULL value first.
    Descending,
}

/// Placement of SQL NULL values for one ordering key.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NullOrdering {
    /// NULL values precede non-NULL values.
    First,
    /// NULL values follow non-NULL values.
    Last,
}

/// One projected expression and optional authored alias.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectItem {
    /// Projected expression.
    pub expression: Expression,
    /// Explicit `AS` alias.
    pub alias: Option<Spanned<SqlIdentifier>>,
}

/// Initial table reference with optional explicit alias.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableReference {
    /// Catalog table name.
    pub name: Spanned<SqlIdentifier>,
    /// Explicit `AS` alias.
    pub alias: Option<Spanned<SqlIdentifier>>,
    /// Complete reference range.
    pub span: Span,
}

/// One source-spanned SQL expression.
#[derive(Clone, Debug, PartialEq)]
pub struct Expression {
    /// Expression meaning.
    pub kind: ExpressionKind,
    /// Complete expression source range.
    pub span: Span,
}

/// Initial SQL expression tree.
#[derive(Clone, Debug, PartialEq)]
pub enum ExpressionKind {
    /// Literal scalar or NULL.
    Literal(Literal),
    /// Anonymous or indexed parameter.
    Parameter(Parameter),
    /// Unqualified or table-qualified column reference.
    Column {
        /// Optional qualifier before `.`.
        qualifier: Option<Spanned<SqlIdentifier>>,
        /// Column name.
        name: Spanned<SqlIdentifier>,
    },
    /// Projection wildcard `*`.
    Wildcard,
    /// Prefix operator.
    Unary {
        /// Operator.
        operator: UnaryOperator,
        /// Operand.
        expression: Box<Expression>,
    },
    /// Infix operator.
    Binary {
        /// Left operand.
        left: Box<Expression>,
        /// Operator.
        operator: BinaryOperator,
        /// Right operand.
        right: Box<Expression>,
    },
    /// `IS [NOT] NULL` predicate.
    IsNull {
        /// Tested expression.
        expression: Box<Expression>,
        /// Whether `NOT` is present.
        negated: bool,
    },
    /// Explicit `CAST(expression AS type)` conversion.
    Cast {
        /// Value to convert.
        expression: Box<Expression>,
        /// Authored target type.
        type_name: Spanned<SqlIdentifier>,
    },
    /// Scalar or aggregate function invocation.
    Function {
        /// Authored function name.
        name: Spanned<SqlIdentifier>,
        /// Authored arguments; `COUNT(*)` contains one wildcard.
        arguments: Vec<Expression>,
    },
}

/// Authored literal retained for checked binding.
#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    /// SQL NULL.
    Null,
    /// Boolean scalar.
    Boolean(bool),
    /// Authored numeric bytes.
    Number(String),
    /// Decoded UTF-8 string.
    String(String),
}

/// Prefix expression operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnaryOperator {
    /// Boolean `NOT`.
    Not,
    /// Numeric unary plus.
    Plus,
    /// Numeric negation.
    Minus,
}

/// Infix expression operator in precedence order defined by the parser.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BinaryOperator {
    /// Boolean `OR`.
    Or,
    /// Boolean `AND`.
    And,
    /// Equality.
    Equal,
    /// Inequality.
    NotEqual,
    /// Less-than.
    Less,
    /// Less-than-or-equal.
    LessEqual,
    /// Greater-than.
    Greater,
    /// Greater-than-or-equal.
    GreaterEqual,
    /// Text concatenation.
    Concatenate,
    /// Addition.
    Add,
    /// Subtraction.
    Subtract,
    /// Multiplication.
    Multiply,
    /// Division.
    Divide,
    /// Remainder.
    Remainder,
}
