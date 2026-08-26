/// Half-open UTF-8 byte range in the original SQL source.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct Span {
    /// Inclusive starting byte offset.
    pub start: usize,
    /// Exclusive ending byte offset.
    pub end: usize,
}

impl Span {
    /// Constructs a source range. Frontend producers guarantee `start <= end`.
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Returns the byte width of this range.
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns whether this range contains no bytes.
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Returns the smallest range covering both ranges.
    #[must_use]
    pub const fn cover(self, other: Self) -> Self {
        Self {
            start: if self.start < other.start {
                self.start
            } else {
                other.start
            },
            end: if self.end > other.end {
                self.end
            } else {
                other.end
            },
        }
    }
}

/// A value associated with its original SQL source range.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Spanned<T> {
    /// Parsed value.
    pub value: T,
    /// Original source range.
    pub span: Span,
}

impl<T> Spanned<T> {
    /// Wraps a value with its source range.
    pub const fn new(value: T, span: Span) -> Self {
        Self { value, span }
    }
}
