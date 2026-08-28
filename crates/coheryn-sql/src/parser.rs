use crate::{
    tokenize, Assignment, BinaryOperator, ColumnDefinition, CreateIndexStatement,
    CreateTableStatement, DeleteStatement, Diagnostic, DropIndexStatement, DropTableStatement,
    ExplainStatement, Expression, ExpressionKind, HybridSearchClause, InsertStatement, JoinClause,
    JoinKind, Keyword, Literal, NullOrdering, Operator, OrderByItem, ReindexStatement, SelectItem,
    SelectStatement, SortDirection, Spanned, SqlIdentifier, Statement, StatementKind,
    TableReference, Token, TokenKind, UnaryOperator, UpdateStatement,
};

/// Parses exactly one SQL statement into the Coheryn-owned AST.
///
/// # Errors
///
/// Returns a source-spanned lexer or parser [`Diagnostic`]. Unsupported or
/// trailing syntax is rejected rather than ignored.
pub fn parse(source: &str) -> Result<Statement, Diagnostic> {
    Parser::new(tokenize(source)?).statement()
}

struct Parser {
    tokens: Vec<Token>,
    cursor: usize,
    expression_depth: usize,
}

impl Parser {
    const fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            cursor: 0,
            expression_depth: 0,
        }
    }

    fn statement(mut self) -> Result<Statement, Diagnostic> {
        let statement = self.statement_body(true)?;
        if self.at(&TokenKind::Semicolon) {
            self.advance();
        }
        if !self.at(&TokenKind::EndOfInput) {
            return Err(Diagnostic::parse(
                "SQL0102",
                self.current().span,
                "trailing tokens after one SQL statement",
            ));
        }
        Ok(statement)
    }

    fn statement_body(&mut self, allow_explain: bool) -> Result<Statement, Diagnostic> {
        let statement = match self.current().kind {
            TokenKind::Keyword(Keyword::Select) => self.select()?,
            TokenKind::Keyword(Keyword::Create) => {
                match self.tokens.get(self.cursor + 1).map(|token| &token.kind) {
                    Some(TokenKind::Keyword(Keyword::Index | Keyword::Unique)) => {
                        self.create_index()?
                    }
                    _ => self.create_table()?,
                }
            }
            TokenKind::Keyword(Keyword::Drop) => {
                match self.tokens.get(self.cursor + 1).map(|token| &token.kind) {
                    Some(TokenKind::Keyword(Keyword::Index)) => self.drop_index()?,
                    _ => self.drop_table()?,
                }
            }
            TokenKind::Keyword(Keyword::Insert) => self.insert()?,
            TokenKind::Keyword(Keyword::Update) => self.update()?,
            TokenKind::Keyword(Keyword::Delete) => self.delete()?,
            TokenKind::Keyword(Keyword::Begin) => self.control(StatementKind::Begin),
            TokenKind::Keyword(Keyword::Commit) => self.control(StatementKind::Commit),
            TokenKind::Keyword(Keyword::Rollback) => self.control(StatementKind::Rollback),
            TokenKind::Keyword(Keyword::Checkpoint) => self.control(StatementKind::Checkpoint),
            TokenKind::Keyword(Keyword::Vacuum) => self.control(StatementKind::Vacuum),
            TokenKind::Keyword(Keyword::Analyze) => self.control(StatementKind::Analyze),
            TokenKind::Keyword(Keyword::Reindex) => self.reindex()?,
            TokenKind::Keyword(Keyword::Integrity) => self.integrity_check()?,
            TokenKind::Keyword(Keyword::Explain) if allow_explain => self.explain()?,
            _ => return Err(self.expected("SQL statement")),
        };
        Ok(statement)
    }

    fn explain(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Explain)?.span;
        let analyze = self.consume_keyword(Keyword::Analyze);
        let statement = self.statement_body(false)?;
        Ok(Statement {
            span: start.cover(statement.span),
            kind: StatementKind::Explain(ExplainStatement {
                analyze,
                statement: Box::new(statement),
            }),
        })
    }

    fn control(&mut self, kind: StatementKind) -> Statement {
        let token = self.advance().clone();
        Statement {
            kind,
            span: token.span,
        }
    }

    fn reindex(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Reindex)?.span;
        let name = self.identifier()?;
        Ok(Statement {
            span: start.cover(name.span),
            kind: StatementKind::Reindex(ReindexStatement { name }),
        })
    }

    fn integrity_check(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Integrity)?.span;
        let end = self.expect_keyword(Keyword::Check)?.span;
        Ok(Statement {
            span: start.cover(end),
            kind: StatementKind::IntegrityCheck,
        })
    }

    fn select(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Select)?.span;
        let distinct = self.consume_keyword(Keyword::Distinct);
        let mut projection = Vec::new();
        loop {
            projection.push(self.select_item()?);
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        let from = if self.consume_keyword(Keyword::From) {
            Some(self.table_reference()?)
        } else {
            None
        };
        let mut joins = Vec::new();
        while let Some((kind, start)) = self.join_kind()? {
            let table = self.table_reference()?;
            self.expect_keyword(Keyword::On)?;
            let predicate = self.expression(0)?;
            joins.push(JoinClause {
                kind,
                span: start.cover(predicate.span),
                table,
                predicate,
            });
        }
        if from.is_none() && !joins.is_empty() {
            return Err(Diagnostic::parse(
                "SQL0101",
                joins[0].span,
                "JOIN requires a FROM input",
            ));
        }
        let hybrid_search = if self.consume_keyword(Keyword::Search) {
            Some(self.hybrid_search_clause()?)
        } else {
            None
        };
        let filter = if self.consume_keyword(Keyword::Where) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let group_by = if self.consume_keyword(Keyword::Group) {
            self.expect_keyword(Keyword::By)?;
            self.expression_list()?
        } else {
            Vec::new()
        };
        let having = if self.consume_keyword(Keyword::Having) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let order_by = if self.consume_keyword(Keyword::Order) {
            self.expect_keyword(Keyword::By)?;
            self.order_by_list()?
        } else {
            Vec::new()
        };
        let limit = if self.consume_keyword(Keyword::Limit) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let offset = if self.consume_keyword(Keyword::Offset) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let end = self.previous_span();
        Ok(Statement {
            kind: StatementKind::Select(SelectStatement {
                distinct,
                projection,
                from,
                joins,
                hybrid_search,
                filter,
                group_by,
                having,
                order_by,
                limit,
                offset,
            }),
            span: start.cover(end),
        })
    }

    fn hybrid_search_clause(&mut self) -> Result<HybridSearchClause, Diagnostic> {
        let start = self.previous_span();
        self.expect_keyword(Keyword::Hybrid)?;
        self.expect(&TokenKind::LeftParen, "'('")?;
        self.expect_named("TEXT_COLUMN")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let text_column = self.identifier()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("VECTOR_COLUMN")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let vector_column = self.identifier()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("TEXT_QUERY")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let text_query = self.string_value()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("VECTOR_QUERY")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        self.expect(&TokenKind::LeftParen, "'('")?;
        let mut vector_query = Vec::new();
        loop {
            vector_query.push(self.signed_number()?);
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RightParen, "')'")?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("TEXT_WEIGHT")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let text_weight = self.signed_number()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("VECTOR_WEIGHT")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let vector_weight = self.signed_number()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("CANDIDATE_DEPTH")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let candidate_depth = self.signed_number()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("EF_SEARCH")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let ef_search = self.signed_number()?;
        self.expect(&TokenKind::Comma, "','")?;
        self.expect_named("RANK_CONSTANT")?;
        self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
        let rank_constant = self.signed_number()?;
        let end = self.expect(&TokenKind::RightParen, "')'")?.span;
        Ok(HybridSearchClause {
            text_column,
            vector_column,
            text_query,
            vector_query,
            text_weight,
            vector_weight,
            candidate_depth,
            ef_search,
            rank_constant,
            span: start.cover(end),
        })
    }

    fn expect_named(&mut self, expected: &str) -> Result<(), Diagnostic> {
        let identifier = self.identifier()?;
        if !identifier.value.quoted && identifier.value.value.eq_ignore_ascii_case(expected) {
            Ok(())
        } else {
            Err(Diagnostic::parse(
                "SQL0101",
                identifier.span,
                format!("expected {expected}"),
            ))
        }
    }

    fn string_value(&mut self) -> Result<Spanned<String>, Diagnostic> {
        let token = self.advance().clone();
        match token.kind {
            TokenKind::String(value) => Ok(Spanned::new(value, token.span)),
            _ => Err(Diagnostic::parse(
                "SQL0101",
                token.span,
                "expected string literal",
            )),
        }
    }

    fn signed_number(&mut self) -> Result<Spanned<String>, Diagnostic> {
        let sign = match self.current().kind {
            TokenKind::Operator(Operator::Plus) => {
                let span = self.advance().span;
                Some(("", span))
            }
            TokenKind::Operator(Operator::Minus) => {
                let span = self.advance().span;
                Some(("-", span))
            }
            _ => None,
        };
        let token = self.advance().clone();
        let TokenKind::Number(number) = token.kind else {
            return Err(Diagnostic::parse(
                "SQL0101",
                token.span,
                "expected numeric literal",
            ));
        };
        let (prefix, span) = sign.map_or(("", token.span), |(prefix, span)| {
            (prefix, span.cover(token.span))
        });
        Ok(Spanned::new(format!("{prefix}{number}"), span))
    }

    fn join_kind(&mut self) -> Result<Option<(JoinKind, crate::Span)>, Diagnostic> {
        let TokenKind::Keyword(
            keyword @ (Keyword::Join
            | Keyword::Inner
            | Keyword::Left
            | Keyword::Right
            | Keyword::Full),
        ) = self.current().kind
        else {
            return Ok(None);
        };
        let start = self.advance().span;
        let kind = match keyword {
            Keyword::Join => JoinKind::Inner,
            Keyword::Inner => {
                self.expect_keyword(Keyword::Join)?;
                JoinKind::Inner
            }
            Keyword::Left if self.consume_keyword(Keyword::Semi) => {
                self.expect_keyword(Keyword::Join)?;
                JoinKind::LeftSemi
            }
            Keyword::Left if self.consume_keyword(Keyword::Anti) => {
                self.expect_keyword(Keyword::Join)?;
                JoinKind::LeftAnti
            }
            Keyword::Left => {
                self.consume_keyword(Keyword::Outer);
                self.expect_keyword(Keyword::Join)?;
                JoinKind::LeftOuter
            }
            Keyword::Right => {
                self.consume_keyword(Keyword::Outer);
                self.expect_keyword(Keyword::Join)?;
                JoinKind::RightOuter
            }
            Keyword::Full => {
                self.consume_keyword(Keyword::Outer);
                self.expect_keyword(Keyword::Join)?;
                JoinKind::FullOuter
            }
            _ => unreachable!("join introducer classified above"),
        };
        Ok(Some((kind, start)))
    }

    fn order_by_list(&mut self) -> Result<Vec<OrderByItem>, Diagnostic> {
        let mut items = Vec::new();
        loop {
            let expression = self.expression(0)?;
            let direction = if self.consume_keyword(Keyword::Desc) {
                SortDirection::Descending
            } else {
                self.consume_keyword(Keyword::Asc);
                SortDirection::Ascending
            };
            let null_ordering = if self.consume_keyword(Keyword::Nulls) {
                if self.consume_keyword(Keyword::First) {
                    NullOrdering::First
                } else {
                    self.expect_keyword(Keyword::Last)?;
                    NullOrdering::Last
                }
            } else if direction == SortDirection::Ascending {
                NullOrdering::Last
            } else {
                NullOrdering::First
            };
            items.push(OrderByItem {
                expression,
                direction,
                null_ordering,
            });
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        Ok(items)
    }

    fn create_table(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Create)?.span;
        self.expect_keyword(Keyword::Table)?;
        let if_not_exists = if self.consume_keyword(Keyword::If) {
            self.expect_keyword(Keyword::Not)?;
            self.expect_keyword(Keyword::Exists)?;
            true
        } else {
            false
        };
        let name = self.identifier()?;
        self.expect(&TokenKind::LeftParen, "'('")?;
        let mut columns = Vec::new();
        loop {
            let column_name = self.identifier()?;
            let type_name = self.identifier()?;
            let nullable = if self.consume_keyword(Keyword::Not) {
                self.expect_keyword(Keyword::Null)?;
                false
            } else {
                self.consume_keyword(Keyword::Null);
                true
            };
            let span = column_name.span.cover(self.previous_span());
            columns.push(ColumnDefinition {
                name: column_name,
                type_name,
                nullable,
                span,
            });
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RightParen, "')'")?.span;
        Ok(Statement {
            kind: StatementKind::CreateTable(CreateTableStatement {
                if_not_exists,
                name,
                columns,
            }),
            span: start.cover(end),
        })
    }

    fn drop_table(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Drop)?.span;
        self.expect_keyword(Keyword::Table)?;
        let if_exists = if self.consume_keyword(Keyword::If) {
            self.expect_keyword(Keyword::Exists)?;
            true
        } else {
            false
        };
        let name = self.identifier()?;
        Ok(Statement {
            span: start.cover(name.span),
            kind: StatementKind::DropTable(DropTableStatement { if_exists, name }),
        })
    }

    fn create_index(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Create)?.span;
        let unique = self.consume_keyword(Keyword::Unique);
        self.expect_keyword(Keyword::Index)?;
        let if_not_exists = if self.consume_keyword(Keyword::If) {
            self.expect_keyword(Keyword::Not)?;
            self.expect_keyword(Keyword::Exists)?;
            true
        } else {
            false
        };
        let name = self.identifier()?;
        self.expect_keyword(Keyword::On)?;
        let table = self.identifier()?;
        self.expect(&TokenKind::LeftParen, "'('")?;
        let column = self.identifier()?;
        let end = self.expect(&TokenKind::RightParen, "')'")?.span;
        Ok(Statement {
            kind: StatementKind::CreateIndex(CreateIndexStatement {
                if_not_exists,
                unique,
                name,
                table,
                column,
            }),
            span: start.cover(end),
        })
    }

    fn drop_index(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Drop)?.span;
        self.expect_keyword(Keyword::Index)?;
        let if_exists = if self.consume_keyword(Keyword::If) {
            self.expect_keyword(Keyword::Exists)?;
            true
        } else {
            false
        };
        let name = self.identifier()?;
        Ok(Statement {
            span: start.cover(name.span),
            kind: StatementKind::DropIndex(DropIndexStatement { if_exists, name }),
        })
    }

    fn insert(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Insert)?.span;
        self.expect_keyword(Keyword::Into)?;
        let table = self.identifier()?;
        let columns = if self.consume(&TokenKind::LeftParen) {
            let columns = self.identifier_list()?;
            self.expect(&TokenKind::RightParen, "')'")?;
            columns
        } else {
            Vec::new()
        };
        self.expect_keyword(Keyword::Values)?;
        let mut rows = Vec::new();
        loop {
            self.expect(&TokenKind::LeftParen, "'('")?;
            rows.push(self.expression_list()?);
            self.expect(&TokenKind::RightParen, "')'")?;
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        let returning = self.returning()?;
        let end = returning
            .last()
            .map_or_else(|| self.previous_span(), select_item_span);
        Ok(Statement {
            span: start.cover(end),
            kind: StatementKind::Insert(InsertStatement {
                table,
                columns,
                rows,
                returning,
            }),
        })
    }

    fn update(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Update)?.span;
        let table = self.identifier()?;
        self.expect_keyword(Keyword::Set)?;
        let mut assignments = Vec::new();
        loop {
            let column = self.identifier()?;
            self.expect(&TokenKind::Operator(Operator::Equal), "'='")?;
            let value = self.expression(0)?;
            let span = column.span.cover(value.span);
            assignments.push(Assignment {
                column,
                value,
                span,
            });
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        let filter = if self.consume_keyword(Keyword::Where) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let returning = self.returning()?;
        let end = returning.last().map_or_else(
            || {
                filter.as_ref().map_or_else(
                    || assignments.last().expect("assignment is nonempty").span,
                    |filter| filter.span,
                )
            },
            select_item_span,
        );
        Ok(Statement {
            span: start.cover(end),
            kind: StatementKind::Update(UpdateStatement {
                table,
                assignments,
                filter,
                returning,
            }),
        })
    }

    fn delete(&mut self) -> Result<Statement, Diagnostic> {
        let start = self.expect_keyword(Keyword::Delete)?.span;
        self.expect_keyword(Keyword::From)?;
        let table = self.identifier()?;
        let filter = if self.consume_keyword(Keyword::Where) {
            Some(self.expression(0)?)
        } else {
            None
        };
        let returning = self.returning()?;
        let end = returning.last().map_or_else(
            || filter.as_ref().map_or(table.span, |filter| filter.span),
            select_item_span,
        );
        Ok(Statement {
            span: start.cover(end),
            kind: StatementKind::Delete(DeleteStatement {
                table,
                filter,
                returning,
            }),
        })
    }

    fn returning(&mut self) -> Result<Vec<SelectItem>, Diagnostic> {
        if !self.consume_keyword(Keyword::Returning) {
            return Ok(Vec::new());
        }
        let mut items = Vec::new();
        loop {
            items.push(self.select_item()?);
            if !self.consume(&TokenKind::Comma) {
                break;
            }
        }
        Ok(items)
    }

    fn identifier_list(&mut self) -> Result<Vec<Spanned<SqlIdentifier>>, Diagnostic> {
        let mut identifiers = vec![self.identifier()?];
        while self.consume(&TokenKind::Comma) {
            identifiers.push(self.identifier()?);
        }
        Ok(identifiers)
    }

    fn expression_list(&mut self) -> Result<Vec<Expression>, Diagnostic> {
        let mut expressions = vec![self.expression(0)?];
        while self.consume(&TokenKind::Comma) {
            expressions.push(self.expression(0)?);
        }
        Ok(expressions)
    }

    fn previous_span(&self) -> crate::Span {
        self.tokens[self.cursor.saturating_sub(1)].span
    }

    fn select_item(&mut self) -> Result<SelectItem, Diagnostic> {
        let expression = self.expression(0)?;
        let alias = if self.consume_keyword(Keyword::As) {
            Some(self.identifier()?)
        } else {
            None
        };
        Ok(SelectItem { expression, alias })
    }

    fn table_reference(&mut self) -> Result<TableReference, Diagnostic> {
        let name = self.identifier()?;
        let alias = if self.consume_keyword(Keyword::As)
            || matches!(self.current().kind, TokenKind::Identifier(_))
        {
            Some(self.identifier()?)
        } else {
            None
        };
        let span = alias
            .as_ref()
            .map_or(name.span, |alias| name.span.cover(alias.span));
        Ok(TableReference { name, alias, span })
    }

    fn expression(&mut self, minimum_precedence: u8) -> Result<Expression, Diagnostic> {
        // Keep a conservative bound because each recursive parse frame owns a
        // complete expression result and function calls add argument state.
        if self.expression_depth == 128 {
            return Err(Diagnostic::parse(
                "SQL0103",
                self.current().span,
                "SQL expression nesting exceeds the configured limit",
            ));
        }
        self.expression_depth += 1;
        let result = self.expression_inner(minimum_precedence);
        self.expression_depth -= 1;
        result
    }

    fn expression_inner(&mut self, minimum_precedence: u8) -> Result<Expression, Diagnostic> {
        let mut left = self.prefix()?;
        loop {
            if self.at_keyword(Keyword::Is) && 3 >= minimum_precedence {
                self.advance();
                let negated = self.consume_keyword(Keyword::Not);
                let end = self.expect_keyword(Keyword::Null)?.span;
                let span = left.span.cover(end);
                left = Expression {
                    kind: ExpressionKind::IsNull {
                        expression: Box::new(left),
                        negated,
                    },
                    span,
                };
                continue;
            }
            let Some((operator, precedence)) = self.binary_operator() else {
                break;
            };
            if precedence < minimum_precedence {
                break;
            }
            self.advance();
            let right = self.expression(precedence + 1)?;
            let span = left.span.cover(right.span);
            left = Expression {
                kind: ExpressionKind::Binary {
                    left: Box::new(left),
                    operator,
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn prefix(&mut self) -> Result<Expression, Diagnostic> {
        let operator = match self.current().kind {
            TokenKind::Keyword(Keyword::Not) => Some(UnaryOperator::Not),
            TokenKind::Operator(Operator::Plus) => Some(UnaryOperator::Plus),
            TokenKind::Operator(Operator::Minus) => Some(UnaryOperator::Minus),
            _ => None,
        };
        if let Some(operator) = operator {
            let start = self.advance().span;
            let expression = self.expression(7)?;
            let span = start.cover(expression.span);
            return Ok(Expression {
                kind: ExpressionKind::Unary {
                    operator,
                    expression: Box::new(expression),
                },
                span,
            });
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expression, Diagnostic> {
        let token = self.advance().clone();
        let (kind, span) = match token.kind {
            TokenKind::String(value) => {
                (ExpressionKind::Literal(Literal::String(value)), token.span)
            }
            TokenKind::Number(value) => {
                (ExpressionKind::Literal(Literal::Number(value)), token.span)
            }
            TokenKind::Parameter(parameter) => (ExpressionKind::Parameter(parameter), token.span),
            TokenKind::Keyword(Keyword::Null) => {
                (ExpressionKind::Literal(Literal::Null), token.span)
            }
            TokenKind::Keyword(Keyword::True) => {
                (ExpressionKind::Literal(Literal::Boolean(true)), token.span)
            }
            TokenKind::Keyword(Keyword::False) => {
                (ExpressionKind::Literal(Literal::Boolean(false)), token.span)
            }
            TokenKind::Keyword(Keyword::Cast) => {
                self.expect(&TokenKind::LeftParen, "'('")?;
                let expression = self.expression(0)?;
                self.expect_keyword(Keyword::As)?;
                let type_name = self.identifier()?;
                let end = self.expect(&TokenKind::RightParen, "')'")?.span;
                return Ok(Expression {
                    kind: ExpressionKind::Cast {
                        expression: Box::new(expression),
                        type_name,
                    },
                    span: token.span.cover(end),
                });
            }
            TokenKind::Operator(Operator::Multiply) => (ExpressionKind::Wildcard, token.span),
            TokenKind::Identifier(identifier) => {
                let first = Spanned::new(identifier, token.span);
                if self.consume(&TokenKind::LeftParen) {
                    let arguments = if self.consume(&TokenKind::RightParen) {
                        Vec::new()
                    } else {
                        let arguments = self.expression_list()?;
                        let end = self.expect(&TokenKind::RightParen, "')'")?.span;
                        return Ok(Expression {
                            kind: ExpressionKind::Function {
                                name: first,
                                arguments,
                            },
                            span: token.span.cover(end),
                        });
                    };
                    (
                        ExpressionKind::Function {
                            name: first,
                            arguments,
                        },
                        token.span.cover(self.previous_span()),
                    )
                } else if self.consume(&TokenKind::Dot) {
                    let name = self.identifier()?;
                    let span = first.span.cover(name.span);
                    (
                        ExpressionKind::Column {
                            qualifier: Some(first),
                            name,
                        },
                        span,
                    )
                } else {
                    (
                        ExpressionKind::Column {
                            qualifier: None,
                            name: first,
                        },
                        token.span,
                    )
                }
            }
            TokenKind::LeftParen => {
                let expression = self.expression(0)?;
                let end = self.expect(&TokenKind::RightParen, "')'")?.span;
                let span = token.span.cover(end);
                return Ok(Expression {
                    kind: expression.kind,
                    span,
                });
            }
            _ => {
                return Err(Diagnostic::parse(
                    "SQL0101",
                    token.span,
                    "expected expression",
                ))
            }
        };
        Ok(Expression { kind, span })
    }

    fn binary_operator(&self) -> Option<(BinaryOperator, u8)> {
        match self.current().kind {
            TokenKind::Keyword(Keyword::Or) => Some((BinaryOperator::Or, 1)),
            TokenKind::Keyword(Keyword::And) => Some((BinaryOperator::And, 2)),
            TokenKind::Operator(Operator::Equal) => Some((BinaryOperator::Equal, 3)),
            TokenKind::Operator(Operator::NotEqual) => Some((BinaryOperator::NotEqual, 3)),
            TokenKind::Operator(Operator::Less) => Some((BinaryOperator::Less, 3)),
            TokenKind::Operator(Operator::LessEqual) => Some((BinaryOperator::LessEqual, 3)),
            TokenKind::Operator(Operator::Greater) => Some((BinaryOperator::Greater, 3)),
            TokenKind::Operator(Operator::GreaterEqual) => Some((BinaryOperator::GreaterEqual, 3)),
            TokenKind::Operator(Operator::Concatenate) => Some((BinaryOperator::Concatenate, 4)),
            TokenKind::Operator(Operator::Plus) => Some((BinaryOperator::Add, 5)),
            TokenKind::Operator(Operator::Minus) => Some((BinaryOperator::Subtract, 5)),
            TokenKind::Operator(Operator::Multiply) => Some((BinaryOperator::Multiply, 6)),
            TokenKind::Operator(Operator::Divide) => Some((BinaryOperator::Divide, 6)),
            TokenKind::Operator(Operator::Remainder) => Some((BinaryOperator::Remainder, 6)),
            _ => None,
        }
    }

    fn identifier(&mut self) -> Result<Spanned<SqlIdentifier>, Diagnostic> {
        let token = self.advance().clone();
        match token.kind {
            TokenKind::Identifier(identifier) => Ok(Spanned::new(identifier, token.span)),
            _ => Err(Diagnostic::parse(
                "SQL0101",
                token.span,
                "expected identifier",
            )),
        }
    }

    fn expect_keyword(&mut self, keyword: Keyword) -> Result<&Token, Diagnostic> {
        if self.at_keyword(keyword) {
            Ok(self.advance())
        } else {
            Err(self.expected("keyword"))
        }
    }

    fn expect(&mut self, kind: &TokenKind, label: &str) -> Result<&Token, Diagnostic> {
        if self.at(kind) {
            Ok(self.advance())
        } else {
            Err(self.expected(label))
        }
    }

    fn expected(&self, expected: &str) -> Diagnostic {
        Diagnostic::parse(
            "SQL0101",
            self.current().span,
            format!("expected {expected}"),
        )
    }

    fn consume_keyword(&mut self, keyword: Keyword) -> bool {
        if self.at_keyword(keyword) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn consume(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn at_keyword(&self, keyword: Keyword) -> bool {
        self.current().kind == TokenKind::Keyword(keyword)
    }

    fn at(&self, kind: &TokenKind) -> bool {
        self.current().kind == *kind
    }

    fn current(&self) -> &Token {
        &self.tokens[self.cursor]
    }

    fn advance(&mut self) -> &Token {
        let index = self.cursor;
        if self.tokens[index].kind != TokenKind::EndOfInput {
            self.cursor += 1;
        }
        &self.tokens[index]
    }
}

fn select_item_span(item: &SelectItem) -> crate::Span {
    item.alias.as_ref().map_or(item.expression.span, |alias| {
        item.expression.span.cover(alias.span)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_explain_and_explain_analyze_as_statement_wrappers() {
        let StatementKind::Explain(explain) = parse("EXPLAIN SELECT 1").unwrap().kind else {
            panic!("expected explain");
        };
        assert!(!explain.analyze);
        assert!(matches!(explain.statement.kind, StatementKind::Select(_)));

        let StatementKind::Explain(explain) =
            parse("EXPLAIN ANALYZE DELETE FROM events").unwrap().kind
        else {
            panic!("expected explain analyze");
        };
        assert!(explain.analyze);
        assert!(matches!(explain.statement.kind, StatementKind::Delete(_)));

        let error = parse("EXPLAIN EXPLAIN SELECT 1").unwrap_err();
        assert_eq!(error.code, "SQL0101");
    }

    #[test]
    fn parses_select_with_precedence_qualification_and_clauses() {
        let statement = parse(
            "SELECT d.body AS text, 1 + 2 * 3 FROM Documents AS d \
             WHERE d.body IS NOT NULL AND $1 = 7 \
             ORDER BY text DESC NULLS LAST, 1 + 2 * 3 LIMIT 10 OFFSET 2;",
        )
        .unwrap();
        let StatementKind::Select(select) = statement.kind else {
            panic!("expected select")
        };
        assert_eq!(select.projection.len(), 2);
        assert_eq!(select.from.unwrap().name.value.value, "Documents");
        let ExpressionKind::Binary { operator, .. } = select.projection[1].expression.kind else {
            panic!("expected addition")
        };
        assert_eq!(operator, BinaryOperator::Add);
        assert!(select.filter.is_some());
        assert_eq!(select.order_by.len(), 2);
        assert_eq!(select.order_by[0].direction, SortDirection::Descending);
        assert_eq!(select.order_by[0].null_ordering, NullOrdering::Last);
        assert_eq!(select.order_by[1].null_ordering, NullOrdering::Last);
        assert!(select.limit.is_some());
        assert!(select.offset.is_some());
    }

    #[test]
    fn parses_explicit_bounded_hybrid_search_clause() {
        let statement = parse(
            "SELECT body FROM documents SEARCH HYBRID (\
             TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
             VECTOR_QUERY = (0.1, -0.2), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
             CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60) \
             WHERE body IS NOT NULL LIMIT 5",
        )
        .unwrap();
        let StatementKind::Select(select) = statement.kind else {
            panic!("expected SELECT");
        };
        let hybrid = select.hybrid_search.unwrap();
        assert_eq!(hybrid.text_column.value.value, "body");
        assert_eq!(hybrid.vector_column.value.value, "embedding");
        assert_eq!(hybrid.text_query.value, "alpha");
        assert_eq!(
            hybrid
                .vector_query
                .iter()
                .map(|value| value.value.as_str())
                .collect::<Vec<_>>(),
            vec!["0.1", "-0.2"]
        );
        assert!(select.filter.is_some());
        assert!(select.limit.is_some());
    }

    #[test]
    fn parses_grouping_and_aggregate_calls() {
        let StatementKind::Select(select) = parse(
            "SELECT body, COUNT(*), SUM(count), MIN(count), MAX(count) \
             FROM Documents GROUP BY body ORDER BY body",
        )
        .unwrap()
        .kind
        else {
            panic!("expected select")
        };
        assert_eq!(select.group_by.len(), 1);
        assert_eq!(select.projection.len(), 5);
        let ExpressionKind::Function { name, arguments } = &select.projection[1].expression.kind
        else {
            panic!("expected aggregate call")
        };
        assert_eq!(name.value.value, "COUNT");
        assert!(matches!(arguments[0].kind, ExpressionKind::Wildcard));
    }

    #[test]
    fn parses_having_between_grouping_and_ordering() {
        let StatementKind::Select(select) = parse(
            "SELECT category, SUM(amount) + 1 AS adjusted FROM metrics \
             GROUP BY category HAVING SUM(amount) > 1 ORDER BY adjusted",
        )
        .unwrap()
        .kind
        else {
            panic!("expected select");
        };
        assert!(select.having.is_some());
        assert_eq!(select.group_by.len(), 1);
        assert_eq!(select.order_by.len(), 1);
        assert!(matches!(
            select.projection[1].expression.kind,
            ExpressionKind::Binary { .. }
        ));
    }

    #[test]
    fn parses_chained_inner_joins_with_explicit_predicates() {
        let StatementKind::Select(select) = parse(
            "SELECT c.name, o.id, d.label FROM customers AS c \
             INNER JOIN orders AS o ON c.id = o.customer_id \
             JOIN discounts AS d ON o.id = d.order_id",
        )
        .unwrap()
        .kind
        else {
            panic!("expected select")
        };
        assert_eq!(select.joins.len(), 2);
        assert_eq!(
            select.joins[0].table.alias.as_ref().unwrap().value.value,
            "o"
        );
        assert!(matches!(
            select.joins[1].predicate.kind,
            ExpressionKind::Binary {
                operator: BinaryOperator::Equal,
                ..
            }
        ));
    }

    #[test]
    fn parses_outer_semi_and_anti_join_variants() {
        for (syntax, expected) in [
            ("LEFT JOIN", JoinKind::LeftOuter),
            ("LEFT OUTER JOIN", JoinKind::LeftOuter),
            ("RIGHT JOIN", JoinKind::RightOuter),
            ("RIGHT OUTER JOIN", JoinKind::RightOuter),
            ("FULL JOIN", JoinKind::FullOuter),
            ("FULL OUTER JOIN", JoinKind::FullOuter),
            ("LEFT SEMI JOIN", JoinKind::LeftSemi),
            ("LEFT ANTI JOIN", JoinKind::LeftAnti),
        ] {
            let sql = format!("SELECT l.id FROM lefts l {syntax} rights r ON l.id = r.id");
            let StatementKind::Select(select) = parse(&sql).unwrap().kind else {
                panic!("expected select");
            };
            assert_eq!(select.joins[0].kind, expected, "{syntax}");
        }
    }

    #[test]
    fn parses_casts_and_nested_scalar_calls() {
        let StatementKind::Select(select) = parse("SELECT CAST(LOWER('ABC') AS TEXT), LENGTH('é')")
            .unwrap()
            .kind
        else {
            panic!("expected select")
        };
        let ExpressionKind::Cast {
            expression,
            type_name,
        } = &select.projection[0].expression.kind
        else {
            panic!("expected cast")
        };
        assert_eq!(type_name.value.value, "TEXT");
        assert!(matches!(expression.kind, ExpressionKind::Function { .. }));
    }

    #[test]
    fn parses_transaction_control_and_parenthesized_expression() {
        assert_eq!(parse("BEGIN;").unwrap().kind, StatementKind::Begin);
        assert_eq!(parse("commit").unwrap().kind, StatementKind::Commit);
        let statement = parse("SELECT (1 + 2) * 3").unwrap();
        let StatementKind::Select(select) = statement.kind else {
            panic!("expected select")
        };
        let ExpressionKind::Binary { operator, .. } = select.projection[0].expression.kind else {
            panic!("expected multiplication")
        };
        assert_eq!(operator, BinaryOperator::Multiply);
    }

    #[test]
    fn parses_governed_administration_statements() {
        assert_eq!(
            parse("CHECKPOINT;").unwrap().kind,
            StatementKind::Checkpoint
        );
        assert_eq!(parse("vacuum").unwrap().kind, StatementKind::Vacuum);
        assert_eq!(parse("ANALYZE").unwrap().kind, StatementKind::Analyze);
        assert_eq!(
            parse("INTEGRITY CHECK").unwrap().kind,
            StatementKind::IntegrityCheck
        );
        let StatementKind::Reindex(reindex) = parse("REINDEX events_id").unwrap().kind else {
            panic!("expected reindex")
        };
        assert_eq!(reindex.name.value.value, "events_id");
        assert_eq!(parse("INTEGRITY").unwrap_err().code, "SQL0101");
    }

    #[test]
    fn rejects_empty_projection_and_trailing_statement() {
        assert_eq!(parse("SELECT FROM t").unwrap_err().code, "SQL0101");
        assert_eq!(parse("SELECT 1; SELECT 2").unwrap_err().code, "SQL0102");
    }

    #[test]
    fn rejects_adversarial_expression_nesting_before_stack_exhaustion() {
        let sql = format!("SELECT {}1{}", "(".repeat(300), ")".repeat(300));
        let error = parse(&sql).unwrap_err();
        assert_eq!(error.code, "SQL0103");
        assert_eq!(error.stage, crate::SqlStage::Parse);
    }

    #[test]
    fn parses_create_and_drop_table() {
        let statement = parse(
            "CREATE TABLE IF NOT EXISTS Documents \
             (id UINT64 NOT NULL, body TEXT, payload BLOB NULL);",
        )
        .unwrap();
        let StatementKind::CreateTable(create) = statement.kind else {
            panic!("expected create table")
        };
        assert!(create.if_not_exists);
        assert_eq!(create.name.value.value, "Documents");
        assert_eq!(create.columns.len(), 3);
        assert!(!create.columns[0].nullable);
        assert!(create.columns[1].nullable);

        let StatementKind::DropTable(drop) = parse("DROP TABLE IF EXISTS documents").unwrap().kind
        else {
            panic!("expected drop table")
        };
        assert!(drop.if_exists);

        let StatementKind::CreateIndex(create) =
            parse("CREATE UNIQUE INDEX IF NOT EXISTS documents_body_uq ON documents (body)")
                .unwrap()
                .kind
        else {
            panic!("expected create index")
        };
        assert!(create.unique);
        assert!(create.if_not_exists);
        assert_eq!(create.table.value.value, "documents");
        assert_eq!(create.column.value.value, "body");
        let StatementKind::DropIndex(drop) = parse("DROP INDEX IF EXISTS documents_body_uq")
            .unwrap()
            .kind
        else {
            panic!("expected drop index")
        };
        assert!(drop.if_exists);
    }

    #[test]
    fn parses_insert_update_delete_and_returning() {
        let StatementKind::Insert(insert) =
            parse("INSERT INTO docs (id, body) VALUES (1, 'a'), (2, 'b') RETURNING id")
                .unwrap()
                .kind
        else {
            panic!("expected insert")
        };
        assert_eq!(insert.columns.len(), 2);
        assert_eq!(insert.rows.len(), 2);
        assert_eq!(insert.returning.len(), 1);

        let StatementKind::Update(update) =
            parse("UPDATE docs SET body = 'new', id = id + 1 WHERE id = 2 RETURNING *")
                .unwrap()
                .kind
        else {
            panic!("expected update")
        };
        assert_eq!(update.assignments.len(), 2);
        assert!(update.filter.is_some());
        assert_eq!(update.returning.len(), 1);

        let StatementKind::Delete(delete) =
            parse("DELETE FROM docs WHERE id = ? RETURNING id AS removed")
                .unwrap()
                .kind
        else {
            panic!("expected delete")
        };
        assert!(delete.filter.is_some());
        assert_eq!(
            delete.returning[0].alias.as_ref().unwrap().value.value,
            "removed"
        );
    }
}
