//! Persistent row codecs, slotted heap pages, and overflow-chain primitives.

mod overflow;
mod page;
mod row;
mod table;

pub use overflow::{decode_overflow_chain, encode_overflow_chain, OverflowError};
pub use page::{HeapError, HeapPage, SlotId};
pub use row::{decode_row, encode_row, OverflowRef, RowError, RowMetadata, RowRecord, StoredValue};
pub use table::{HeapFile, HeapFileError, RowLocation};
