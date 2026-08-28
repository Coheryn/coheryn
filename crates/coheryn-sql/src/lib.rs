//! Coheryn-owned SQL syntax, diagnostics, binding, and logical plans.
//!
//! Parser implementation details terminate at this crate boundary. Downstream
//! planning and execution consume only the source-spanned types defined here.

mod ast;
mod batch;
mod binder;
mod diagnostic;
mod executor;
mod lexer;
mod normalize;
mod parser;
mod physical;
mod plan;
mod span;
mod statistics;

pub use ast::{
    Assignment, BinaryOperator, ColumnDefinition, CreateIndexStatement, CreateTableStatement,
    DeleteStatement, DropIndexStatement, DropTableStatement, ExplainStatement, Expression,
    ExpressionKind, HybridSearchClause, InsertStatement, JoinClause, JoinKind, Literal,
    NullOrdering, OrderByItem, ReindexStatement, SelectItem, SelectStatement, SortDirection,
    Statement, StatementKind, TableReference, UnaryOperator, UpdateStatement,
};
pub use batch::{
    execute_batch, execute_physical_batch, BatchResult, ColumnVector, ExecutionBudget, RecordBatch,
};
pub use binder::{
    bind, scalar_function_metadata, AggregateFunction, BoundAssignment, BoundColumnDefinition,
    BoundCreateIndex, BoundCreateTable, BoundDelete, BoundDropIndex, BoundDropTable, BoundExplain,
    BoundExpression, BoundExpressionKind, BoundHybridSearch, BoundInsert, BoundJoin, BoundOrderKey,
    BoundReindex, BoundSelect, BoundStatement, BoundStatementKind, BoundTargetColumn, BoundType,
    BoundUpdate, FunctionVolatility, ScalarFunction, ScalarFunctionMetadata, SchemaDependency,
};
pub use diagnostic::{Diagnostic, SqlStage};
pub use executor::{
    execute_direct, execute_physical_direct, CancellationToken, DirectContext,
    DirectIndexDefinition, DirectRow, ExecutionError, Parameters, QueryResult, ResultRow,
    ScalarValue,
};
pub use lexer::{
    tokenize, Keyword, LexerOptions, Operator, Parameter, SqlIdentifier, Token, TokenKind,
};
pub use normalize::{normalize, NormalizationReport, NormalizedPlan};
pub use parser::parse;
pub use physical::{
    physicalize, physicalize_with_statistics, render_physical_plan, AggregateMethod,
    CandidateCostEvidence, CandidateFilterMethod, CostComparison, CostEstimate, DistinctMethod,
    ExecutionMode, ExplainRow, HybridCandidateStrategy, HybridPlanningEvidence, HybridSearchMethod,
    JoinMethod, PhysicalOperator, PhysicalPlan, PlanCost, PlanningError, SortMethod,
    TableAccessMethod,
};
pub use plan::{
    lower, AdministrationCommand, LogicalOperator, LogicalOutput, LogicalPlan, TransactionAction,
};
pub use span::{Span, Spanned};
pub use statistics::{
    CardinalityEstimate, ColumnStatistics, IndexEvidence, NoStatistics, StatisticsError,
    StatisticsProvider, TableStatistics,
};
