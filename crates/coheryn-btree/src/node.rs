use coheryn_page::PageId;
use std::error::Error;
use std::fmt;

const NODE_MAGIC: u32 = u32::from_le_bytes(*b"COBI");
const NODE_VERSION: u16 = 1;
const NODE_HEADER_SIZE: usize = 48;
const LEAF_KIND: u8 = 1;
const INTERNAL_KIND: u8 = 2;
const INLINE_KEY: u8 = 0;
const OVERFLOW_KEY: u8 = 1;

/// One versioned B+Tree+ leaf entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexEntry {
    /// Ordered key bytes. Ordering is unsigned lexicographic.
    pub key: Vec<u8>,
    /// Covering value or logical-row reference bytes.
    pub value: Vec<u8>,
    /// Transaction that created this entry.
    pub created_tx: u64,
    /// Transaction that deleted this entry, or zero while live.
    pub deleted_tx: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StoredKey {
    pub(crate) bytes: Vec<u8>,
    pub(crate) overflow: Option<PageId>,
    pub(crate) overflow_length: Option<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StoredEntry {
    pub(crate) key: StoredKey,
    pub(crate) value: Vec<u8>,
    pub(crate) created_tx: u64,
    pub(crate) deleted_tx: u64,
}

impl StoredEntry {
    pub(crate) fn public(&self) -> IndexEntry {
        IndexEntry {
            key: self.key.bytes.clone(),
            value: self.value.clone(),
            created_tx: self.created_tx,
            deleted_tx: self.deleted_tx,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Child {
    pub(crate) first_key: StoredKey,
    pub(crate) page_id: PageId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Node {
    Leaf {
        previous: Option<PageId>,
        next: Option<PageId>,
        entries: Vec<StoredEntry>,
    },
    Internal {
        children: Vec<Child>,
    },
}

impl Node {
    pub(crate) fn encode(&self, capacity: usize) -> Result<Vec<u8>, NodeError> {
        if capacity < NODE_HEADER_SIZE {
            return Err(NodeError::PageTooSmall(capacity));
        }
        let prefix = self.prefix();
        let mut bytes = vec![0_u8; capacity];
        put_u32(&mut bytes, 0, NODE_MAGIC);
        put_u16(&mut bytes, 4, NODE_VERSION);
        bytes[6] = match self {
            Self::Leaf { .. } => LEAF_KIND,
            Self::Internal { .. } => INTERNAL_KIND,
        };
        let count = match self {
            Self::Leaf { entries, .. } => entries.len(),
            Self::Internal { children } => children.len().saturating_sub(1),
        };
        put_u32(
            &mut bytes,
            8,
            u32::try_from(count).map_err(|_| NodeError::TooManyEntries)?,
        );
        put_u32(
            &mut bytes,
            12,
            u32::try_from(prefix.len()).map_err(|_| NodeError::EntryTooLarge)?,
        );
        match self {
            Self::Leaf { previous, next, .. } => {
                put_u64(&mut bytes, 24, previous.map_or(0, |page| page.0));
                put_u64(&mut bytes, 32, next.map_or(0, |page| page.0));
            }
            Self::Internal { children } => {
                let first = children.first().ok_or(NodeError::InternalWithoutChild)?;
                put_u64(&mut bytes, 40, first.page_id.0);
            }
        }
        let mut cursor = NODE_HEADER_SIZE;
        append(&mut bytes, &mut cursor, &prefix)?;
        match self {
            Self::Leaf { entries, .. } => {
                for entry in entries {
                    encode_key(&mut bytes, &mut cursor, &entry.key, &prefix)?;
                    append_u32(&mut bytes, &mut cursor, entry.value.len())?;
                    append_u64(&mut bytes, &mut cursor, entry.created_tx)?;
                    append_u64(&mut bytes, &mut cursor, entry.deleted_tx)?;
                    append(&mut bytes, &mut cursor, &entry.value)?;
                }
            }
            Self::Internal { children } => {
                for child in children.iter().skip(1) {
                    encode_key(&mut bytes, &mut cursor, &child.first_key, &prefix)?;
                    append_u64(&mut bytes, &mut cursor, child.page_id.0)?;
                }
            }
        }
        put_u32(
            &mut bytes,
            16,
            u32::try_from(cursor).map_err(|_| NodeError::EntryTooLarge)?,
        );
        Ok(bytes)
    }

    pub(crate) fn decode(payload: &[u8]) -> Result<Self, NodeError> {
        if payload.len() < NODE_HEADER_SIZE {
            return Err(NodeError::Truncated);
        }
        if get_u32(payload, 0) != NODE_MAGIC {
            return Err(NodeError::InvalidMagic);
        }
        let version = get_u16(payload, 4);
        if version != NODE_VERSION {
            return Err(NodeError::UnsupportedVersion(version));
        }
        if payload[7] != 0 || get_u32(payload, 20) != 0 {
            return Err(NodeError::InvalidReservedBytes);
        }
        let count = usize::try_from(get_u32(payload, 8)).map_err(|_| NodeError::TooManyEntries)?;
        let prefix_length =
            usize::try_from(get_u32(payload, 12)).map_err(|_| NodeError::EntryTooLarge)?;
        let used = usize::try_from(get_u32(payload, 16)).map_err(|_| NodeError::EntryTooLarge)?;
        if used < NODE_HEADER_SIZE || used > payload.len() {
            return Err(NodeError::InvalidUsedLength);
        }
        if payload[used..].iter().any(|byte| *byte != 0) {
            return Err(NodeError::NonZeroPadding);
        }
        let mut cursor = NODE_HEADER_SIZE;
        let prefix = take(payload, &mut cursor, prefix_length, used)?.to_vec();
        let node = match payload[6] {
            LEAF_KIND => {
                if get_u64(payload, 40) != 0 {
                    return Err(NodeError::InvalidReservedBytes);
                }
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    let key = decode_key(payload, &mut cursor, used, &prefix)?;
                    let value_length = read_usize(payload, &mut cursor, used)?;
                    let created_tx = read_u64(payload, &mut cursor, used)?;
                    let deleted_tx = read_u64(payload, &mut cursor, used)?;
                    let value = take(payload, &mut cursor, value_length, used)?.to_vec();
                    entries.push(StoredEntry {
                        key,
                        value,
                        created_tx,
                        deleted_tx,
                    });
                }
                Node::Leaf {
                    previous: nonzero_page(get_u64(payload, 24)),
                    next: nonzero_page(get_u64(payload, 32)),
                    entries,
                }
            }
            INTERNAL_KIND => {
                if get_u64(payload, 24) != 0 || get_u64(payload, 32) != 0 {
                    return Err(NodeError::InvalidReservedBytes);
                }
                let first =
                    nonzero_page(get_u64(payload, 40)).ok_or(NodeError::InternalWithoutChild)?;
                let mut children = Vec::with_capacity(count.saturating_add(1));
                children.push(Child {
                    first_key: StoredKey {
                        bytes: Vec::new(),
                        overflow: None,
                        overflow_length: None,
                    },
                    page_id: first,
                });
                for _ in 0..count {
                    let first_key = decode_key(payload, &mut cursor, used, &prefix)?;
                    let page_id = nonzero_page(read_u64(payload, &mut cursor, used)?)
                        .ok_or(NodeError::InvalidChild)?;
                    children.push(Child { first_key, page_id });
                }
                Node::Internal { children }
            }
            other => return Err(NodeError::InvalidKind(other)),
        };
        if cursor != used {
            return Err(NodeError::InvalidUsedLength);
        }
        Ok(node)
    }

    fn prefix(&self) -> Vec<u8> {
        let keys: Vec<&StoredKey> = match self {
            Self::Leaf { entries, .. } => entries.iter().map(|entry| &entry.key).collect(),
            Self::Internal { children } => children
                .iter()
                .skip(1)
                .map(|child| &child.first_key)
                .collect(),
        };
        if keys.is_empty() || keys.iter().any(|key| key.overflow.is_some()) {
            return Vec::new();
        }
        let first = &keys[0].bytes;
        let length = keys.iter().skip(1).fold(first.len(), |limit, key| {
            first[..limit]
                .iter()
                .zip(&key.bytes)
                .take_while(|(left, right)| left == right)
                .count()
        });
        first[..length].to_vec()
    }
}

fn encode_key(
    output: &mut [u8],
    cursor: &mut usize,
    key: &StoredKey,
    prefix: &[u8],
) -> Result<(), NodeError> {
    if let Some(page_id) = key.overflow {
        append(output, cursor, &[OVERFLOW_KEY])?;
        append_u32(
            output,
            cursor,
            key.overflow_length.unwrap_or(key.bytes.len()),
        )?;
        append_u64(output, cursor, page_id.0)?;
    } else {
        let suffix = key
            .bytes
            .strip_prefix(prefix)
            .ok_or(NodeError::InvalidPrefix)?;
        append(output, cursor, &[INLINE_KEY])?;
        append_u32(output, cursor, suffix.len())?;
        append(output, cursor, suffix)?;
    }
    Ok(())
}

fn decode_key(
    input: &[u8],
    cursor: &mut usize,
    used: usize,
    prefix: &[u8],
) -> Result<StoredKey, NodeError> {
    let tag = *take(input, cursor, 1, used)?
        .first()
        .ok_or(NodeError::Truncated)?;
    match tag {
        INLINE_KEY => {
            let suffix_length = read_usize(input, cursor, used)?;
            let suffix = take(input, cursor, suffix_length, used)?;
            let mut bytes = Vec::with_capacity(prefix.len().saturating_add(suffix.len()));
            bytes.extend_from_slice(prefix);
            bytes.extend_from_slice(suffix);
            Ok(StoredKey {
                bytes,
                overflow: None,
                overflow_length: None,
            })
        }
        OVERFLOW_KEY => {
            let total_length = read_usize(input, cursor, used)?;
            let page_id = nonzero_page(read_u64(input, cursor, used)?)
                .ok_or(NodeError::InvalidOverflowReference)?;
            Ok(StoredKey {
                bytes: Vec::new(),
                overflow: Some(page_id),
                overflow_length: Some(total_length),
            })
        }
        other => Err(NodeError::InvalidKeyKind(other)),
    }
}

fn append(output: &mut [u8], cursor: &mut usize, value: &[u8]) -> Result<(), NodeError> {
    let end = cursor
        .checked_add(value.len())
        .ok_or(NodeError::EntryTooLarge)?;
    output
        .get_mut(*cursor..end)
        .ok_or(NodeError::EntryTooLarge)?
        .copy_from_slice(value);
    *cursor = end;
    Ok(())
}

fn append_u32(output: &mut [u8], cursor: &mut usize, value: usize) -> Result<(), NodeError> {
    let value = u32::try_from(value).map_err(|_| NodeError::EntryTooLarge)?;
    append(output, cursor, &value.to_le_bytes())
}

fn append_u64(output: &mut [u8], cursor: &mut usize, value: u64) -> Result<(), NodeError> {
    append(output, cursor, &value.to_le_bytes())
}

fn take<'a>(
    input: &'a [u8],
    cursor: &mut usize,
    length: usize,
    used: usize,
) -> Result<&'a [u8], NodeError> {
    let end = cursor.checked_add(length).ok_or(NodeError::Truncated)?;
    if end > used {
        return Err(NodeError::Truncated);
    }
    let value = input.get(*cursor..end).ok_or(NodeError::Truncated)?;
    *cursor = end;
    Ok(value)
}

fn read_usize(input: &[u8], cursor: &mut usize, used: usize) -> Result<usize, NodeError> {
    usize::try_from(read_u32(input, cursor, used)?).map_err(|_| NodeError::EntryTooLarge)
}

fn read_u32(input: &[u8], cursor: &mut usize, used: usize) -> Result<u32, NodeError> {
    let bytes: [u8; 4] = take(input, cursor, 4, used)?
        .try_into()
        .map_err(|_| NodeError::Truncated)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(input: &[u8], cursor: &mut usize, used: usize) -> Result<u64, NodeError> {
    let bytes: [u8; 8] = take(input, cursor, 8, used)?
        .try_into()
        .map_err(|_| NodeError::Truncated)?;
    Ok(u64::from_le_bytes(bytes))
}

fn nonzero_page(raw: u64) -> Option<PageId> {
    (raw != 0).then_some(PageId(raw))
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
            .expect("checked bounds"),
    )
}
fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked bounds"),
    )
}
fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

/// B+Tree+ node encoding or structural validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NodeError {
    /// Physical payload cannot contain the fixed node header.
    PageTooSmall(usize),
    /// Entry or encoded node exceeds page capacity.
    EntryTooLarge,
    /// Node contains too many entries for the format.
    TooManyEntries,
    /// Node payload is truncated.
    Truncated,
    /// Node magic is invalid.
    InvalidMagic,
    /// Node version is unsupported.
    UnsupportedVersion(u16),
    /// Node kind is unknown.
    InvalidKind(u8),
    /// Key representation is unknown.
    InvalidKeyKind(u8),
    /// Header or padding reserved bytes are nonzero.
    InvalidReservedBytes,
    /// Used-length metadata is inconsistent.
    InvalidUsedLength,
    /// Unused page capacity is not canonical zero padding.
    NonZeroPadding,
    /// Prefix compression metadata is inconsistent.
    InvalidPrefix,
    /// Internal node lacks its leftmost child.
    InternalWithoutChild,
    /// Internal child page ID is invalid.
    InvalidChild,
    /// Overflow-key page ID is invalid.
    InvalidOverflowReference,
}

impl fmt::Display for NodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageTooSmall(size) => write!(formatter, "B+Tree payload {size} is too small"),
            Self::EntryTooLarge => write!(formatter, "B+Tree entry exceeds page capacity"),
            Self::TooManyEntries => write!(formatter, "too many B+Tree entries"),
            Self::Truncated => write!(formatter, "truncated B+Tree node"),
            Self::InvalidMagic => write!(formatter, "invalid B+Tree node magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported B+Tree node version {version}")
            }
            Self::InvalidKind(kind) => write!(formatter, "invalid B+Tree node kind {kind}"),
            Self::InvalidKeyKind(kind) => write!(formatter, "invalid B+Tree key kind {kind}"),
            Self::InvalidReservedBytes => write!(formatter, "nonzero reserved B+Tree bytes"),
            Self::InvalidUsedLength => write!(formatter, "invalid B+Tree used length"),
            Self::NonZeroPadding => write!(formatter, "nonzero B+Tree page padding"),
            Self::InvalidPrefix => write!(formatter, "invalid B+Tree key prefix"),
            Self::InternalWithoutChild => write!(formatter, "B+Tree internal node has no child"),
            Self::InvalidChild => write!(formatter, "invalid B+Tree child reference"),
            Self::InvalidOverflowReference => write!(formatter, "invalid overflow-key reference"),
        }
    }
}

impl Error for NodeError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_round_trip_uses_prefix_compression() {
        let node = Node::Leaf {
            previous: Some(PageId(3)),
            next: Some(PageId(8)),
            entries: vec![
                StoredEntry {
                    key: StoredKey {
                        bytes: b"customer:0001".to_vec(),
                        overflow: None,
                        overflow_length: None,
                    },
                    value: b"first".to_vec(),
                    created_tx: 1,
                    deleted_tx: 0,
                },
                StoredEntry {
                    key: StoredKey {
                        bytes: b"customer:0002".to_vec(),
                        overflow: None,
                        overflow_length: None,
                    },
                    value: b"second".to_vec(),
                    created_tx: 2,
                    deleted_tx: 7,
                },
            ],
        };
        let encoded = node.encode(512).unwrap();
        assert_eq!(get_u32(&encoded, 12), 12);
        assert_eq!(Node::decode(&encoded).unwrap(), node);
    }

    #[test]
    fn rejects_noncanonical_padding() {
        let node = Node::Leaf {
            previous: None,
            next: None,
            entries: Vec::new(),
        };
        let mut encoded = node.encode(256).unwrap();
        *encoded.last_mut().unwrap() = 1;
        assert_eq!(Node::decode(&encoded), Err(NodeError::NonZeroPadding));
    }
}
