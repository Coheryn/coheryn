use crate::Span;
use std::error::Error;
use std::fmt;

/// Query-pipeline stage that emitted a diagnostic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SqlStage {
    /// Tokenization failure.
    Lex,
    /// Grammar failure.
    Parse,
    /// Catalog or type resolution failure.
    Bind,
    /// Logical or physical planning failure.
    Plan,
    /// Runtime query failure.
    Execute,
}

/// Stable structured SQL diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    /// Stable machine-readable engine code.
    pub code: &'static str,
    /// Pipeline stage that detected the error.
    pub stage: SqlStage,
    /// Primary original-source range.
    pub span: Span,
    /// Human-readable detail; callers must not parse this field.
    pub message: String,
}

impl Diagnostic {
    pub(crate) fn lex(code: &'static str, span: Span, message: impl Into<String>) -> Self {
        Self {
            code,
            stage: SqlStage::Lex,
            span,
            message: message.into(),
        }
    }

    pub(crate) fn parse(code: &'static str, span: Span, message: impl Into<String>) -> Self {
        Self {
            code,
            stage: SqlStage::Parse,
            span,
            message: message.into(),
        }
    }

    pub(crate) fn bind(code: &'static str, span: Span, message: impl Into<String>) -> Self {
        Self {
            code,
            stage: SqlStage::Bind,
            span,
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} at bytes {}..{}: {}",
            self.code, self.span.start, self.span.end, self.message
        )
    }
}

impl Error for Diagnostic {}
