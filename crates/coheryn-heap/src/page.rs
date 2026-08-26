use coheryn_types::RowId;
use std::error::Error;
use std::fmt;

const HEAP_MAGIC: u32 = u32::from_le_bytes(*b"COHH");
const HEAP_VERSION: u16 = 1;
const HEAP_HEADER_SIZE: usize = 32;
const HEAP_HEADER_SIZE_U16: u16 = 32;
const SLOT_SIZE: usize = 16;
const SLOT_LIVE: u16 = 1;
const SLOT_DELETED: u16 = 2;

/// Stable slot-directory index within one heap page.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SlotId(pub u16);

/// Validated, mutable slotted-page payload.
pub struct HeapPage {
    bytes: Vec<u8>,
}

impl HeapPage {
    /// Creates an empty heap payload occupying the provided physical capacity.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] when capacity cannot hold the header or cannot be
    /// represented by format version 1.
    pub fn new(capacity: usize) -> Result<Self, HeapError> {
        if capacity < HEAP_HEADER_SIZE + SLOT_SIZE + 1 {
            return Err(HeapError::PageTooSmall(capacity));
        }
        let free_end = u16::try_from(capacity).map_err(|_| HeapError::PageTooLarge(capacity))?;
        let mut bytes = vec![0_u8; capacity];
        put_u32(&mut bytes, 0, HEAP_MAGIC);
        put_u16(&mut bytes, 4, HEAP_VERSION);
        put_u16(&mut bytes, 6, HEAP_HEADER_SIZE_U16);
        put_u16(&mut bytes, 8, 0);
        put_u16(&mut bytes, 10, 0);
        put_u16(&mut bytes, 12, HEAP_HEADER_SIZE_U16);
        put_u16(&mut bytes, 14, free_end);
        put_u64(&mut bytes, 16, 0);
        put_u32(&mut bytes, 24, 0);
        put_u32(&mut bytes, 28, 0);
        Ok(Self { bytes })
    }

    /// Opens and validates an existing heap payload.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] for malformed headers, slots, tuple bounds,
    /// overlapping live tuples, duplicate row IDs, or inconsistent counters.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, HeapError> {
        let page = Self { bytes };
        page.validate()?;
        Ok(page)
    }

    /// Returns the complete fixed-capacity payload for physical-page encoding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes this page and returns its persistent payload.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Number of currently live tuples.
    pub fn live_count(&self) -> u16 {
        get_u16(&self.bytes, 10)
    }

    /// Number of slot entries, including reusable deleted entries.
    pub fn slot_count(&self) -> u16 {
        get_u16(&self.bytes, 8)
    }

    /// Page-local mutation generation.
    pub fn generation(&self) -> u64 {
        get_u64(&self.bytes, 16)
    }

    /// Total bytes available after compaction, excluding a new slot entry.
    pub fn total_free_space(&self) -> usize {
        let live_bytes: usize = (0..self.slot_count())
            .filter_map(|slot| self.slot(SlotId(slot)).ok())
            .filter(|slot| slot.flags == SLOT_LIVE)
            .map(|slot| usize::from(slot.length))
            .sum();
        self.bytes
            .len()
            .saturating_sub(self.free_start())
            .saturating_sub(live_bytes)
    }

    /// Inserts an opaque encoded tuple under a stable logical row ID.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] for oversized tuples, slot exhaustion, or
    /// insufficient reclaimable space. Multiple physical versions of one
    /// logical row ID are permitted for MVCC.
    pub fn insert(&mut self, row_id: RowId, tuple: &[u8]) -> Result<SlotId, HeapError> {
        let tuple_length = u16::try_from(tuple.len()).map_err(|_| HeapError::TupleTooLarge)?;
        let reusable = (0..self.slot_count()).map(SlotId).find(|slot_id| {
            self.slot(*slot_id)
                .is_ok_and(|slot| slot.flags == SLOT_DELETED)
        });
        let slot_cost = if reusable.is_some() { 0 } else { SLOT_SIZE };
        if tuple.len().saturating_add(slot_cost) > self.total_free_space() {
            return Err(HeapError::NoSpace);
        }
        if tuple.len().saturating_add(slot_cost) > self.contiguous_free_space() {
            self.compact()?;
        }

        let slot_id = if let Some(slot_id) = reusable {
            slot_id
        } else {
            let slot_id = SlotId(self.slot_count());
            let next_count = self
                .slot_count()
                .checked_add(1)
                .ok_or(HeapError::SlotCountExhausted)?;
            put_u16(&mut self.bytes, 8, next_count);
            put_u16(
                &mut self.bytes,
                12,
                u16::try_from(HEAP_HEADER_SIZE + usize::from(next_count) * SLOT_SIZE)
                    .map_err(|_| HeapError::SlotCountExhausted)?,
            );
            slot_id
        };
        let offset = self
            .free_end()
            .checked_sub(tuple.len())
            .ok_or(HeapError::NoSpace)?;
        self.bytes[offset..offset + tuple.len()].copy_from_slice(tuple);
        self.write_slot(
            slot_id,
            Slot {
                offset: u16::try_from(offset)
                    .map_err(|_| HeapError::PageTooLarge(self.bytes.len()))?,
                length: tuple_length,
                flags: SLOT_LIVE,
                row_id: row_id.get(),
            },
        )?;
        let next_live_count = self
            .live_count()
            .checked_add(1)
            .ok_or(HeapError::SlotCountExhausted)?;
        put_u16(&mut self.bytes, 10, next_live_count);
        put_u16(
            &mut self.bytes,
            14,
            u16::try_from(offset).map_err(|_| HeapError::NoSpace)?,
        );
        self.bump_generation()?;
        Ok(slot_id)
    }

    /// Returns a tuple by physical slot.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] when the slot is absent, deleted, or corrupt.
    pub fn tuple(&self, slot_id: SlotId) -> Result<&[u8], HeapError> {
        let slot = self.slot(slot_id)?;
        if slot.flags != SLOT_LIVE {
            return Err(HeapError::DeletedSlot(slot_id));
        }
        let start = usize::from(slot.offset);
        let end = start
            .checked_add(usize::from(slot.length))
            .ok_or(HeapError::Corrupt("tuple range overflow"))?;
        self.bytes
            .get(start..end)
            .ok_or(HeapError::Corrupt("tuple outside page"))
    }

    /// Returns the logical row ID stored in a live slot.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] when the slot is absent, deleted, or malformed.
    pub fn row_id(&self, slot_id: SlotId) -> Result<RowId, HeapError> {
        let slot = self.slot(slot_id)?;
        if slot.flags != SLOT_LIVE {
            return Err(HeapError::DeletedSlot(slot_id));
        }
        RowId::new(slot.row_id).ok_or(HeapError::Corrupt("live slot has row ID zero"))
    }

    /// Finds the live physical slot associated with a logical row ID.
    pub fn find_row(&self, row_id: RowId) -> Option<SlotId> {
        (0..self.slot_count()).map(SlotId).find(|slot_id| {
            self.slot(*slot_id)
                .is_ok_and(|slot| slot.flags == SLOT_LIVE && slot.row_id == row_id.get())
        })
    }

    /// Returns all live slots in stable slot-directory order.
    pub fn live_slots(&self) -> Vec<SlotId> {
        (0..self.slot_count())
            .map(SlotId)
            .filter(|slot_id| {
                self.slot(*slot_id)
                    .is_ok_and(|slot| slot.flags == SLOT_LIVE)
            })
            .collect()
    }

    /// Replaces a tuple while preserving its slot and logical row identity.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] for invalid/deleted slots, oversized values, or
    /// insufficient reclaimable space.
    pub fn update(&mut self, slot_id: SlotId, tuple: &[u8]) -> Result<(), HeapError> {
        let old = self.slot(slot_id)?;
        if old.flags != SLOT_LIVE {
            return Err(HeapError::DeletedSlot(slot_id));
        }
        let new_length = u16::try_from(tuple.len()).map_err(|_| HeapError::TupleTooLarge)?;
        if tuple.len() <= usize::from(old.length) {
            let start = usize::from(old.offset);
            let old_end = start + usize::from(old.length);
            self.bytes[start..old_end].fill(0);
            self.bytes[start..start + tuple.len()].copy_from_slice(tuple);
            self.write_slot(
                slot_id,
                Slot {
                    length: new_length,
                    ..old
                },
            )?;
            self.bump_generation()?;
            return Ok(());
        }
        if tuple.len()
            > self
                .total_free_space()
                .saturating_add(usize::from(old.length))
        {
            return Err(HeapError::NoSpace);
        }
        self.mark_deleted(slot_id, old)?;
        self.compact()?;
        let offset = self
            .free_end()
            .checked_sub(tuple.len())
            .ok_or(HeapError::NoSpace)?;
        self.bytes[offset..offset + tuple.len()].copy_from_slice(tuple);
        self.write_slot(
            slot_id,
            Slot {
                offset: u16::try_from(offset).map_err(|_| HeapError::NoSpace)?,
                length: new_length,
                flags: SLOT_LIVE,
                row_id: old.row_id,
            },
        )?;
        let restored_live_count = self
            .live_count()
            .checked_add(1)
            .ok_or(HeapError::SlotCountExhausted)?;
        put_u16(&mut self.bytes, 10, restored_live_count);
        put_u16(
            &mut self.bytes,
            14,
            u16::try_from(offset).map_err(|_| HeapError::NoSpace)?,
        );
        self.bump_generation()?;
        Ok(())
    }

    /// Marks a tuple deleted while retaining its reusable slot entry.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] when the slot is absent, already deleted, or page
    /// metadata is malformed.
    pub fn delete(&mut self, slot_id: SlotId) -> Result<(), HeapError> {
        let slot = self.slot(slot_id)?;
        if slot.flags != SLOT_LIVE {
            return Err(HeapError::DeletedSlot(slot_id));
        }
        self.mark_deleted(slot_id, slot)?;
        self.bump_generation()
    }

    /// Packs live tuple bodies at the end of the page without renumbering slots.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] if existing slot metadata is inconsistent.
    pub fn compact(&mut self) -> Result<(), HeapError> {
        let slot_count = self.slot_count();
        let live_count = self.live_count();
        let generation = self.generation();
        let flags = get_u32(&self.bytes, 24);
        let mut live = Vec::new();
        for number in 0..slot_count {
            let slot_id = SlotId(number);
            let slot = self.slot(slot_id)?;
            if slot.flags == SLOT_LIVE {
                live.push((slot_id, slot.row_id, self.tuple(slot_id)?.to_vec()));
            }
        }
        let mut rebuilt = HeapPage::new(self.bytes.len())?;
        put_u16(&mut rebuilt.bytes, 8, slot_count);
        put_u16(&mut rebuilt.bytes, 10, live_count);
        put_u16(
            &mut rebuilt.bytes,
            12,
            u16::try_from(HEAP_HEADER_SIZE + usize::from(slot_count) * SLOT_SIZE)
                .map_err(|_| HeapError::SlotCountExhausted)?,
        );
        put_u64(
            &mut rebuilt.bytes,
            16,
            generation
                .checked_add(1)
                .ok_or(HeapError::GenerationExhausted)?,
        );
        put_u32(&mut rebuilt.bytes, 24, flags);
        let mut end = self.bytes.len();
        for (slot_id, row_id, tuple) in live {
            end -= tuple.len();
            rebuilt.bytes[end..end + tuple.len()].copy_from_slice(&tuple);
            rebuilt.write_slot(
                slot_id,
                Slot {
                    offset: u16::try_from(end).map_err(|_| HeapError::NoSpace)?,
                    length: u16::try_from(tuple.len()).map_err(|_| HeapError::TupleTooLarge)?,
                    flags: SLOT_LIVE,
                    row_id,
                },
            )?;
        }
        for number in 0..slot_count {
            let slot_id = SlotId(number);
            if rebuilt.slot(slot_id)?.flags != SLOT_LIVE {
                rebuilt.write_slot(
                    slot_id,
                    Slot {
                        offset: 0,
                        length: 0,
                        flags: SLOT_DELETED,
                        row_id: 0,
                    },
                )?;
            }
        }
        put_u16(
            &mut rebuilt.bytes,
            14,
            u16::try_from(end).map_err(|_| HeapError::NoSpace)?,
        );
        self.bytes = rebuilt.bytes;
        Ok(())
    }

    /// Validates all heap-page structural invariants.
    ///
    /// # Errors
    ///
    /// Returns [`HeapError`] on the first malformed header, slot, count, row
    /// identity, or overlapping tuple range.
    pub fn validate(&self) -> Result<(), HeapError> {
        if self.bytes.len() < HEAP_HEADER_SIZE {
            return Err(HeapError::PageTooSmall(self.bytes.len()));
        }
        if self.bytes.len() > usize::from(u16::MAX) {
            return Err(HeapError::PageTooLarge(self.bytes.len()));
        }
        if get_u32(&self.bytes, 0) != HEAP_MAGIC {
            return Err(HeapError::InvalidMagic);
        }
        let version = get_u16(&self.bytes, 4);
        if version != HEAP_VERSION {
            return Err(HeapError::UnsupportedVersion(version));
        }
        if usize::from(get_u16(&self.bytes, 6)) != HEAP_HEADER_SIZE {
            return Err(HeapError::Corrupt("header size mismatch"));
        }
        let expected_free_start = HEAP_HEADER_SIZE + usize::from(self.slot_count()) * SLOT_SIZE;
        if self.free_start() != expected_free_start
            || self.free_start() > self.free_end()
            || self.free_end() > self.bytes.len()
        {
            return Err(HeapError::Corrupt("invalid free-space boundaries"));
        }
        let mut ranges = Vec::new();
        let mut live_count = 0_u16;
        for number in 0..self.slot_count() {
            let slot = self.slot(SlotId(number))?;
            match slot.flags {
                SLOT_LIVE => {
                    live_count = live_count
                        .checked_add(1)
                        .ok_or(HeapError::SlotCountExhausted)?;
                    if slot.row_id == 0 {
                        return Err(HeapError::Corrupt("invalid row ID"));
                    }
                    let start = usize::from(slot.offset);
                    let end = start
                        .checked_add(usize::from(slot.length))
                        .ok_or(HeapError::Corrupt("tuple range overflow"))?;
                    if start < self.free_end() || end > self.bytes.len() {
                        return Err(HeapError::Corrupt("tuple outside data area"));
                    }
                    ranges.push((start, end));
                }
                SLOT_DELETED => {}
                _ => return Err(HeapError::Corrupt("unknown slot state")),
            }
        }
        if live_count != self.live_count() {
            return Err(HeapError::Corrupt("live tuple count mismatch"));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(HeapError::Corrupt("overlapping live tuples"));
        }
        Ok(())
    }

    fn mark_deleted(&mut self, slot_id: SlotId, slot: Slot) -> Result<(), HeapError> {
        let start = usize::from(slot.offset);
        let end = start + usize::from(slot.length);
        self.bytes[start..end].fill(0);
        self.write_slot(
            slot_id,
            Slot {
                offset: 0,
                length: 0,
                flags: SLOT_DELETED,
                row_id: 0,
            },
        )?;
        let live = self
            .live_count()
            .checked_sub(1)
            .ok_or(HeapError::Corrupt("live tuple count underflow"))?;
        put_u16(&mut self.bytes, 10, live);
        Ok(())
    }

    fn slot(&self, slot_id: SlotId) -> Result<Slot, HeapError> {
        if slot_id.0 >= self.slot_count() {
            return Err(HeapError::SlotOutOfBounds(slot_id));
        }
        let base = HEAP_HEADER_SIZE + usize::from(slot_id.0) * SLOT_SIZE;
        Ok(Slot {
            offset: get_u16(&self.bytes, base),
            length: get_u16(&self.bytes, base + 2),
            flags: get_u16(&self.bytes, base + 4),
            row_id: get_u64(&self.bytes, base + 8),
        })
    }

    fn write_slot(&mut self, slot_id: SlotId, slot: Slot) -> Result<(), HeapError> {
        if slot_id.0 >= self.slot_count() {
            return Err(HeapError::SlotOutOfBounds(slot_id));
        }
        let base = HEAP_HEADER_SIZE + usize::from(slot_id.0) * SLOT_SIZE;
        put_u16(&mut self.bytes, base, slot.offset);
        put_u16(&mut self.bytes, base + 2, slot.length);
        put_u16(&mut self.bytes, base + 4, slot.flags);
        put_u16(&mut self.bytes, base + 6, 0);
        put_u64(&mut self.bytes, base + 8, slot.row_id);
        Ok(())
    }

    fn free_start(&self) -> usize {
        usize::from(get_u16(&self.bytes, 12))
    }

    fn free_end(&self) -> usize {
        usize::from(get_u16(&self.bytes, 14))
    }

    fn contiguous_free_space(&self) -> usize {
        self.free_end().saturating_sub(self.free_start())
    }

    fn bump_generation(&mut self) -> Result<(), HeapError> {
        let next = self
            .generation()
            .checked_add(1)
            .ok_or(HeapError::GenerationExhausted)?;
        put_u64(&mut self.bytes, 16, next);
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Slot {
    offset: u16,
    length: u16,
    flags: u16,
    row_id: u64,
}

fn put_u16(buffer: &mut [u8], offset: usize, value: u16) {
    buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
fn put_u32(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(buffer: &mut [u8], offset: usize, value: u64) {
    buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn get_u16(buffer: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        buffer[offset..offset + 2]
            .try_into()
            .expect("checked heap bounds"),
    )
}
fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked heap bounds"),
    )
}
fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked heap bounds"),
    )
}

/// Slotted heap-page operation or validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HeapError {
    /// Payload cannot contain a useful heap page.
    PageTooSmall(usize),
    /// Payload offsets cannot fit format version 1.
    PageTooLarge(usize),
    /// Heap magic is invalid.
    InvalidMagic,
    /// Heap-page version is unsupported.
    UnsupportedVersion(u16),
    /// Slot does not exist.
    SlotOutOfBounds(SlotId),
    /// Slot has been deleted.
    DeletedSlot(SlotId),
    /// Logical row ID already exists on this page.
    DuplicateRow(RowId),
    /// Tuple length cannot fit a version-1 slot.
    TupleTooLarge,
    /// Page lacks sufficient reclaimable space.
    NoSpace,
    /// Slot count can no longer be represented.
    SlotCountExhausted,
    /// Page-local generation can no longer advance.
    GenerationExhausted,
    /// Persistent heap invariants are violated.
    Corrupt(&'static str),
}

impl fmt::Display for HeapError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageTooSmall(size) => write!(formatter, "heap payload {size} is too small"),
            Self::PageTooLarge(size) => write!(formatter, "heap payload {size} is too large"),
            Self::InvalidMagic => write!(formatter, "invalid heap-page magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported heap version {version}")
            }
            Self::SlotOutOfBounds(slot) => {
                write!(formatter, "heap slot {} is out of bounds", slot.0)
            }
            Self::DeletedSlot(slot) => write!(formatter, "heap slot {} is deleted", slot.0),
            Self::DuplicateRow(row_id) => write!(formatter, "row {row_id} already exists on page"),
            Self::TupleTooLarge => write!(formatter, "tuple is too large for a heap slot"),
            Self::NoSpace => write!(formatter, "heap page has insufficient free space"),
            Self::SlotCountExhausted => write!(formatter, "heap slot count exhausted"),
            Self::GenerationExhausted => write!(formatter, "heap generation exhausted"),
            Self::Corrupt(reason) => write!(formatter, "corrupt heap page: {reason}"),
        }
    }
}

impl Error for HeapError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode_row, encode_row, RowMetadata, StoredValue};

    fn row_id(value: u64) -> RowId {
        RowId::new(value).unwrap()
    }

    #[test]
    fn insert_update_delete_and_reuse_preserve_slot_identity() {
        let mut page = HeapPage::new(512).unwrap();
        let first = page.insert(row_id(1), b"one").unwrap();
        let second = page.insert(row_id(2), b"two").unwrap();
        page.update(first, b"a substantially larger first tuple")
            .unwrap();
        assert_eq!(
            page.tuple(first).unwrap(),
            b"a substantially larger first tuple"
        );
        page.delete(second).unwrap();
        let reused = page.insert(row_id(3), b"three").unwrap();
        assert_eq!(reused, second);
        assert_eq!(page.row_id(first).unwrap(), row_id(1));
        assert_eq!(page.row_id(reused).unwrap(), row_id(3));
        page.validate().unwrap();
    }

    #[test]
    fn compaction_preserves_live_encoded_rows() {
        let mut page = HeapPage::new(1024).unwrap();
        let mut expected = Vec::new();
        for value in 1..=8_u64 {
            let tuple = encode_row(
                RowMetadata::default(),
                &[
                    StoredValue::UInt64(value),
                    StoredValue::Text("payload".repeat(usize::try_from(value).unwrap())),
                ],
            )
            .unwrap();
            let slot = page.insert(row_id(value), &tuple).unwrap();
            expected.push((slot, value, tuple));
        }
        for (slot, _, _) in expected.iter().step_by(2) {
            page.delete(*slot).unwrap();
        }
        page.compact().unwrap();
        for (index, (slot, value, tuple)) in expected.iter().enumerate() {
            if index % 2 == 0 {
                assert!(matches!(page.tuple(*slot), Err(HeapError::DeletedSlot(_))));
            } else {
                assert_eq!(page.tuple(*slot).unwrap(), tuple);
                assert_eq!(
                    decode_row(page.tuple(*slot).unwrap()).unwrap().values[0],
                    StoredValue::UInt64(*value)
                );
            }
        }
        page.validate().unwrap();
    }

    #[test]
    fn multiple_versions_of_one_logical_row_can_share_a_page() {
        let mut page = HeapPage::new(512).unwrap();
        let first = page.insert(row_id(9), b"version one").unwrap();
        let second = page.insert(row_id(9), b"version two").unwrap();
        assert_ne!(first, second);
        assert_eq!(page.row_id(first).unwrap(), row_id(9));
        assert_eq!(page.row_id(second).unwrap(), row_id(9));
        page.validate().unwrap();
    }

    #[test]
    fn randomized_operations_preserve_model_and_invariants() {
        let mut page = HeapPage::new(4096).unwrap();
        let mut model: Vec<Option<(RowId, Vec<u8>)>> = Vec::new();
        let mut random = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_row = 1_u64;
        for _ in 0..10_000 {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            match random % 4 {
                0 | 1 => {
                    let length = usize::try_from((random >> 8) % 80 + 1).unwrap();
                    let byte = u8::try_from((random >> 16) & 0xff).unwrap();
                    let tuple = vec![byte; length];
                    if let Ok(slot) = page.insert(row_id(next_row), &tuple) {
                        let index = usize::from(slot.0);
                        if index == model.len() {
                            model.push(Some((row_id(next_row), tuple)));
                        } else {
                            model[index] = Some((row_id(next_row), tuple));
                        }
                        next_row += 1;
                    }
                }
                2 if !model.is_empty() => {
                    let index = usize::try_from(random).unwrap() % model.len();
                    if model[index].is_some() {
                        page.delete(SlotId(u16::try_from(index).unwrap())).unwrap();
                        model[index] = None;
                    }
                }
                3 if !model.is_empty() => {
                    let index = usize::try_from(random).unwrap() % model.len();
                    if let Some((_, tuple)) = &mut model[index] {
                        let byte = u8::try_from((random >> 24) & 0xff).unwrap();
                        let replacement_length = usize::try_from(random % 60).unwrap() + 1;
                        let replacement = vec![byte; replacement_length];
                        if page
                            .update(SlotId(u16::try_from(index).unwrap()), &replacement)
                            .is_ok()
                        {
                            *tuple = replacement;
                        }
                    }
                }
                _ => {}
            }
            page.validate().unwrap();
            for (index, expected) in model.iter().enumerate() {
                let slot = SlotId(u16::try_from(index).unwrap());
                match expected {
                    Some((row_id, tuple)) => {
                        assert_eq!(page.row_id(slot).unwrap(), *row_id);
                        assert_eq!(page.tuple(slot).unwrap(), tuple);
                    }
                    None => assert!(matches!(page.tuple(slot), Err(HeapError::DeletedSlot(_)))),
                }
            }
        }
    }
}
