//! Logical types shared across Coheryn engine components.
//!
//! Persistent byte encodings intentionally live in lower-level storage crates.
//! This crate defines only stable logical identities and public values.

use std::fmt;

/// A stable logical identifier for a table row.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RowId(u64);

impl RowId {
    /// Creates a non-zero logical row identifier.
    ///
    /// Returns `None` for zero, which is reserved as an invalid/on-disk sentinel.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the portable integer representation.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for RowId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A Coheryn scalar value.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// SQL `NULL`.
    Null,
    /// Boolean value.
    Boolean(bool),
    /// Signed 64-bit integer.
    Int64(i64),
    /// Unsigned 64-bit integer.
    UInt64(u64),
    /// IEEE-754 double-precision number.
    Float64(f64),
    /// UTF-8 text.
    Text(String),
    /// Arbitrary bytes.
    Blob(Vec<u8>),
}

#[cfg(test)]
mod tests {
    use super::RowId;

    #[test]
    fn row_id_reserves_zero() {
        assert!(RowId::new(0).is_none());
        assert_eq!(RowId::new(42).map(RowId::get), Some(42));
    }
}
