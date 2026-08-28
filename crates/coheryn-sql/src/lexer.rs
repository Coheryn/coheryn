use crate::{Diagnostic, Span};

/// Resource limits applied before and during SQL tokenization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LexerOptions {
    /// Maximum UTF-8 statement bytes.
    pub max_statement_bytes: usize,
    /// Maximum emitted tokens, including end-of-input.
    pub max_tokens: usize,
    /// Maximum decoded bytes in one identifier or literal.
    pub max_literal_bytes: usize,
}

impl Default for LexerOptions {
    fn default() -> Self {
        Self {
            max_statement_bytes: 1_048_576,
            max_tokens: 100_000,
            max_literal_bytes: 262_144,
        }
    }
}

/// SQL keyword recognized case-insensitively by the frontend.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Keyword {
    /// `SELECT`.
    Select,
    /// `FROM`.
    From,
    /// `WHERE`.
    Where,
    /// `AS`.
    As,
    /// `INSERT`.
    Insert,
    /// `INTO`.
    Into,
    /// `VALUES`.
    Values,
    /// `UPDATE`.
    Update,
    /// `SET`.
    Set,
    /// `DELETE`.
    Delete,
    /// `CREATE`.
    Create,
    /// `TABLE`.
    Table,
    /// `INDEX`.
    Index,
    /// `UNIQUE`.
    Unique,
    /// `DROP`.
    Drop,
    /// `IF`.
    If,
    /// `EXISTS`.
    Exists,
    /// `NOT`.
    Not,
    /// `NULL`.
    Null,
    /// `TRUE`.
    True,
    /// `FALSE`.
    False,
    /// `AND`.
    And,
    /// `OR`.
    Or,
    /// `IS`.
    Is,
    /// `CAST`.
    Cast,
    /// `JOIN`.
    Join,
    /// `LEFT`.
    Left,
    /// `RIGHT`.
    Right,
    /// `FULL`.
    Full,
    /// `INNER`.
    Inner,
    /// `SEMI`.
    Semi,
    /// `ANTI`.
    Anti,
    /// `OUTER`.
    Outer,
    /// `ON`.
    On,
    /// `GROUP`.
    Group,
    /// `BY`.
    By,
    /// `HAVING`.
    Having,
    /// `ORDER`.
    Order,
    /// `ASC`.
    Asc,
    /// `DESC`.
    Desc,
    /// `NULLS`.
    Nulls,
    /// `FIRST`.
    First,
    /// `LAST`.
    Last,
    /// `LIMIT`.
    Limit,
    /// `OFFSET`.
    Offset,
    /// `RETURNING`.
    Returning,
    /// `BEGIN`.
    Begin,
    /// `COMMIT`.
    Commit,
    /// `ROLLBACK`.
    Rollback,
    /// `EXPLAIN`.
    Explain,
    /// `ANALYZE`.
    Analyze,
    /// `DISTINCT`.
    Distinct,
    /// `WITH`.
    With,
    /// `CHECKPOINT`.
    Checkpoint,
    /// `VACUUM`.
    Vacuum,
    /// `REINDEX`.
    Reindex,
    /// `INTEGRITY`.
    Integrity,
    /// `CHECK`.
    Check,
    /// `SEARCH`.
    Search,
    /// `HYBRID`.
    Hybrid,
}

/// Positional SQL parameter marker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Parameter {
    /// Anonymous `?` parameter, numbered later by the binder.
    Anonymous,
    /// Explicit one-based `$n` parameter.
    Indexed(u32),
}

/// SQL operator token.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Operator {
    /// `=`.
    Equal,
    /// `!=` or `<>`.
    NotEqual,
    /// `<`.
    Less,
    /// `<=`.
    LessEqual,
    /// `>`.
    Greater,
    /// `>=`.
    GreaterEqual,
    /// `+`.
    Plus,
    /// `-`.
    Minus,
    /// `*`.
    Multiply,
    /// `/`.
    Divide,
    /// `%`.
    Remainder,
    /// `||`.
    Concatenate,
}

/// Decoded SQL identifier with quoted-name semantics retained.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SqlIdentifier {
    /// Authored/decoded identifier value.
    pub value: String,
    /// Whether the source used double quotes.
    pub quoted: bool,
}

/// One lexical SQL token kind.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TokenKind {
    /// Reserved keyword.
    Keyword(Keyword),
    /// Unquoted or decoded quoted identifier.
    Identifier(SqlIdentifier),
    /// Decoded single-quoted UTF-8 string.
    String(String),
    /// Authored numeric literal retained for checked parsing during binding.
    Number(String),
    /// Positional parameter marker.
    Parameter(Parameter),
    /// Comparison, arithmetic, or concatenation operator.
    Operator(Operator),
    /// `(`.
    LeftParen,
    /// `)`.
    RightParen,
    /// `,`.
    Comma,
    /// `.`.
    Dot,
    /// `;`.
    Semicolon,
    /// End of the input source.
    EndOfInput,
}

/// One token and its half-open UTF-8 byte span.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Token {
    /// Token meaning and decoded value.
    pub kind: TokenKind,
    /// Original source bytes occupied by the token.
    pub span: Span,
}

/// Tokenizes one SQL source using default resource limits.
///
/// # Errors
///
/// Returns [`Diagnostic`] for malformed quoting, numeric/parameter syntax,
/// unsupported characters, or a configured resource limit.
pub fn tokenize(source: &str) -> Result<Vec<Token>, Diagnostic> {
    Lexer::new(source, LexerOptions::default())?.run()
}

struct Lexer<'a> {
    source: &'a str,
    cursor: usize,
    options: LexerOptions,
    tokens: Vec<Token>,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a str, options: LexerOptions) -> Result<Self, Diagnostic> {
        if source.len() > options.max_statement_bytes {
            return Err(Diagnostic::lex(
                "SQL0001",
                Span::new(0, source.len()),
                "SQL statement exceeds the configured byte limit",
            ));
        }
        if options.max_tokens == 0 || options.max_literal_bytes == 0 {
            return Err(Diagnostic::lex(
                "SQL0001",
                Span::new(0, 0),
                "lexer limits must be nonzero",
            ));
        }
        Ok(Self {
            source,
            cursor: 0,
            options,
            tokens: Vec::new(),
        })
    }

    fn run(mut self) -> Result<Vec<Token>, Diagnostic> {
        while self.cursor < self.source.len() {
            self.skip_layout()?;
            if self.cursor == self.source.len() {
                break;
            }
            let start = self.cursor;
            let character = self.advance().expect("cursor is in bounds");
            let kind = match character {
                '"' => TokenKind::Identifier(SqlIdentifier {
                    value: self.quoted(start, '"')?,
                    quoted: true,
                }),
                '\'' => TokenKind::String(self.quoted(start, '\'')?),
                '?' => TokenKind::Parameter(Parameter::Anonymous),
                '$' => TokenKind::Parameter(self.parameter(start)?),
                '(' => TokenKind::LeftParen,
                ')' => TokenKind::RightParen,
                ',' => TokenKind::Comma,
                ';' => TokenKind::Semicolon,
                '.' if self.peek().is_some_and(|next| next.is_ascii_digit()) => {
                    TokenKind::Number(self.number(start, true)?)
                }
                '.' => TokenKind::Dot,
                character if character.is_ascii_digit() => {
                    TokenKind::Number(self.number(start, false)?)
                }
                character if is_identifier_start(character) => self.word(start),
                '=' => TokenKind::Operator(Operator::Equal),
                '+' => TokenKind::Operator(Operator::Plus),
                '-' => TokenKind::Operator(Operator::Minus),
                '*' => TokenKind::Operator(Operator::Multiply),
                '/' => TokenKind::Operator(Operator::Divide),
                '%' => TokenKind::Operator(Operator::Remainder),
                '<' => TokenKind::Operator(self.less_operator()),
                '>' => TokenKind::Operator(self.greater_operator()),
                '!' if self.consume('=') => TokenKind::Operator(Operator::NotEqual),
                '|' if self.consume('|') => TokenKind::Operator(Operator::Concatenate),
                _ => {
                    return Err(Diagnostic::lex(
                        "SQL0002",
                        Span::new(start, self.cursor),
                        format!("unsupported SQL character {character:?}"),
                    ));
                }
            };
            self.push(kind, Span::new(start, self.cursor))?;
        }
        self.push(
            TokenKind::EndOfInput,
            Span::new(self.source.len(), self.source.len()),
        )?;
        Ok(self.tokens)
    }

    fn skip_layout(&mut self) -> Result<(), Diagnostic> {
        loop {
            while self.peek().is_some_and(char::is_whitespace) {
                self.advance();
            }
            if self.remaining().starts_with("--") {
                self.cursor += 2;
                while self.peek().is_some_and(|character| character != '\n') {
                    self.advance();
                }
            } else if self.remaining().starts_with("/*") {
                let start = self.cursor;
                let Some(relative_end) = self.remaining()[2..].find("*/") else {
                    return Err(Diagnostic::lex(
                        "SQL0003",
                        Span::new(start, self.source.len()),
                        "unterminated block comment",
                    ));
                };
                self.cursor += 2 + relative_end + 2;
            } else {
                return Ok(());
            }
        }
    }

    fn quoted(&mut self, start: usize, delimiter: char) -> Result<String, Diagnostic> {
        let mut value = String::new();
        loop {
            let Some(character) = self.advance() else {
                return Err(Diagnostic::lex(
                    "SQL0004",
                    Span::new(start, self.source.len()),
                    "unterminated quoted value",
                ));
            };
            if character == delimiter {
                if self.consume(delimiter) {
                    value.push(delimiter);
                } else {
                    break;
                }
            } else {
                value.push(character);
            }
            if value.len() > self.options.max_literal_bytes {
                return Err(Diagnostic::lex(
                    "SQL0005",
                    Span::new(start, self.cursor),
                    "quoted value exceeds the configured byte limit",
                ));
            }
        }
        Ok(value)
    }

    fn parameter(&mut self, start: usize) -> Result<Parameter, Diagnostic> {
        let digits_start = self.cursor;
        while self
            .peek()
            .is_some_and(|character| character.is_ascii_digit())
        {
            self.advance();
        }
        let raw = &self.source[digits_start..self.cursor];
        let index = raw.parse::<u32>().ok().filter(|index| *index != 0);
        index.map(Parameter::Indexed).ok_or_else(|| {
            Diagnostic::lex(
                "SQL0006",
                Span::new(start, self.cursor),
                "indexed parameter must be $ followed by a nonzero u32",
            )
        })
    }

    fn number(&mut self, start: usize, leading_dot: bool) -> Result<String, Diagnostic> {
        while self
            .peek()
            .is_some_and(|character| character.is_ascii_digit())
        {
            self.advance();
        }
        if !leading_dot && self.consume('.') {
            while self
                .peek()
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.advance();
            }
        }
        if self
            .peek()
            .is_some_and(|character| matches!(character, 'e' | 'E'))
        {
            self.advance();
            if self
                .peek()
                .is_some_and(|character| matches!(character, '+' | '-'))
            {
                self.advance();
            }
            let exponent_start = self.cursor;
            while self
                .peek()
                .is_some_and(|character| character.is_ascii_digit())
            {
                self.advance();
            }
            if exponent_start == self.cursor {
                return Err(Diagnostic::lex(
                    "SQL0007",
                    Span::new(start, self.cursor),
                    "numeric exponent requires at least one digit",
                ));
            }
        }
        let raw = &self.source[start..self.cursor];
        if raw.len() > self.options.max_literal_bytes {
            return Err(Diagnostic::lex(
                "SQL0005",
                Span::new(start, self.cursor),
                "numeric literal exceeds the configured byte limit",
            ));
        }
        Ok(raw.to_owned())
    }

    fn word(&mut self, start: usize) -> TokenKind {
        while self.peek().is_some_and(is_identifier_continue) {
            self.advance();
        }
        let authored = &self.source[start..self.cursor];
        keyword(authored).map_or_else(
            || {
                TokenKind::Identifier(SqlIdentifier {
                    value: authored.to_owned(),
                    quoted: false,
                })
            },
            TokenKind::Keyword,
        )
    }

    fn less_operator(&mut self) -> Operator {
        if self.consume('=') {
            Operator::LessEqual
        } else if self.consume('>') {
            Operator::NotEqual
        } else {
            Operator::Less
        }
    }

    fn greater_operator(&mut self) -> Operator {
        if self.consume('=') {
            Operator::GreaterEqual
        } else {
            Operator::Greater
        }
    }

    fn push(&mut self, kind: TokenKind, span: Span) -> Result<(), Diagnostic> {
        if self.tokens.len() == self.options.max_tokens {
            return Err(Diagnostic::lex(
                "SQL0008",
                span,
                "SQL token count exceeds the configured limit",
            ));
        }
        self.tokens.push(Token { kind, span });
        Ok(())
    }

    fn remaining(&self) -> &'a str {
        &self.source[self.cursor..]
    }

    fn peek(&self) -> Option<char> {
        self.remaining().chars().next()
    }

    fn advance(&mut self) -> Option<char> {
        let character = self.peek()?;
        self.cursor += character.len_utf8();
        Some(character)
    }

    fn consume(&mut self, expected: char) -> bool {
        if self.peek() == Some(expected) {
            self.advance();
            true
        } else {
            false
        }
    }
}

fn is_identifier_start(character: char) -> bool {
    character == '_' || character.is_alphabetic()
}

fn is_identifier_continue(character: char) -> bool {
    character == '_' || character == '$' || character.is_alphanumeric()
}

fn keyword(authored: &str) -> Option<Keyword> {
    match authored.to_ascii_uppercase().as_str() {
        "SELECT" => Some(Keyword::Select),
        "FROM" => Some(Keyword::From),
        "WHERE" => Some(Keyword::Where),
        "AS" => Some(Keyword::As),
        "INSERT" => Some(Keyword::Insert),
        "INTO" => Some(Keyword::Into),
        "VALUES" => Some(Keyword::Values),
        "UPDATE" => Some(Keyword::Update),
        "SET" => Some(Keyword::Set),
        "DELETE" => Some(Keyword::Delete),
        "CREATE" => Some(Keyword::Create),
        "TABLE" => Some(Keyword::Table),
        "INDEX" => Some(Keyword::Index),
        "UNIQUE" => Some(Keyword::Unique),
        "DROP" => Some(Keyword::Drop),
        "IF" => Some(Keyword::If),
        "EXISTS" => Some(Keyword::Exists),
        "NOT" => Some(Keyword::Not),
        "NULL" => Some(Keyword::Null),
        "TRUE" => Some(Keyword::True),
        "FALSE" => Some(Keyword::False),
        "AND" => Some(Keyword::And),
        "OR" => Some(Keyword::Or),
        "IS" => Some(Keyword::Is),
        "CAST" => Some(Keyword::Cast),
        "JOIN" => Some(Keyword::Join),
        "LEFT" => Some(Keyword::Left),
        "RIGHT" => Some(Keyword::Right),
        "FULL" => Some(Keyword::Full),
        "INNER" => Some(Keyword::Inner),
        "SEMI" => Some(Keyword::Semi),
        "ANTI" => Some(Keyword::Anti),
        "OUTER" => Some(Keyword::Outer),
        "ON" => Some(Keyword::On),
        "GROUP" => Some(Keyword::Group),
        "BY" => Some(Keyword::By),
        "HAVING" => Some(Keyword::Having),
        "ORDER" => Some(Keyword::Order),
        "ASC" => Some(Keyword::Asc),
        "DESC" => Some(Keyword::Desc),
        "NULLS" => Some(Keyword::Nulls),
        "FIRST" => Some(Keyword::First),
        "LAST" => Some(Keyword::Last),
        "LIMIT" => Some(Keyword::Limit),
        "OFFSET" => Some(Keyword::Offset),
        "RETURNING" => Some(Keyword::Returning),
        "BEGIN" => Some(Keyword::Begin),
        "COMMIT" => Some(Keyword::Commit),
        "ROLLBACK" => Some(Keyword::Rollback),
        "EXPLAIN" => Some(Keyword::Explain),
        "ANALYZE" => Some(Keyword::Analyze),
        "DISTINCT" => Some(Keyword::Distinct),
        "WITH" => Some(Keyword::With),
        "CHECKPOINT" => Some(Keyword::Checkpoint),
        "VACUUM" => Some(Keyword::Vacuum),
        "REINDEX" => Some(Keyword::Reindex),
        "INTEGRITY" => Some(Keyword::Integrity),
        "CHECK" => Some(Keyword::Check),
        "SEARCH" => Some(Keyword::Search),
        "HYBRID" => Some(Keyword::Hybrid),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_authored_values_comments_and_utf8_spans() {
        let source = "SELECT \"na\"\"me\", 'it''s', café FROM docs -- tail\nWHERE id >= $2;";
        let tokens = tokenize(source).unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Keyword(Keyword::Select));
        assert_eq!(
            tokens[1].kind,
            TokenKind::Identifier(SqlIdentifier {
                value: "na\"me".into(),
                quoted: true
            })
        );
        assert_eq!(tokens[3].kind, TokenKind::String("it's".into()));
        assert!(tokens.iter().any(|token| {
            token.kind
                == TokenKind::Identifier(SqlIdentifier {
                    value: "café".into(),
                    quoted: false,
                })
                && &source[token.span.start..token.span.end] == "café"
        }));
        assert!(tokens
            .iter()
            .any(|token| { token.kind == TokenKind::Operator(Operator::GreaterEqual) }));
        assert!(tokens
            .iter()
            .any(|token| { token.kind == TokenKind::Parameter(Parameter::Indexed(2)) }));
        assert_eq!(tokens.last().unwrap().kind, TokenKind::EndOfInput);
    }

    #[test]
    fn tokenizes_numeric_forms_and_operator_aliases() {
        let tokens = tokenize(".5 + 1. - 2e-3 <> 4 != 5 || 'x'").unwrap();
        let numbers: Vec<_> = tokens
            .iter()
            .filter_map(|token| match &token.kind {
                TokenKind::Number(value) => Some(value.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(numbers, [".5", "1.", "2e-3", "4", "5"]);
        assert_eq!(
            tokens
                .iter()
                .filter(|token| token.kind == TokenKind::Operator(Operator::NotEqual))
                .count(),
            2
        );
    }

    #[test]
    fn rejects_unterminated_input_bad_exponents_and_limits() {
        assert_eq!(tokenize("SELECT 'no").unwrap_err().code, "SQL0004");
        assert_eq!(tokenize("1e+").unwrap_err().code, "SQL0007");
        assert_eq!(tokenize("/* no").unwrap_err().code, "SQL0003");
        let error = Lexer::new(
            "a b",
            LexerOptions {
                max_tokens: 2,
                ..LexerOptions::default()
            },
        )
        .unwrap()
        .run()
        .unwrap_err();
        assert_eq!(error.code, "SQL0008");
    }
}
