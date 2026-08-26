//! Persistent MVCC-aware B+Tree+ indexes and durable logical row directory.

mod node;
mod tree;

pub use node::{IndexEntry, NodeError};
pub use tree::{BPlusTree, BTreeError, IntegrityReport, RowDirectory};
