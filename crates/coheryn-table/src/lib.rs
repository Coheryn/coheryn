//! WAL-backed MVCC heap tables and bounded version vacuum.

mod table;

pub use table::{TransactionalHeap, TransactionalHeapError, VacuumReport};
