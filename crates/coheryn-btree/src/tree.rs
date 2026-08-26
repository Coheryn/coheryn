use crate::node::{Child, IndexEntry, Node, NodeError, StoredEntry, StoredKey};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_heap::{
    decode_overflow_chain, encode_overflow_chain, OverflowError, RowLocation, SlotId,
};
use coheryn_mvcc::{Snapshot, Transaction, TransactionError, TransactionManager};
use coheryn_page::{PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use coheryn_types::RowId;
use coheryn_wal::{PageDelta, RecordType};
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

const INLINE_KEY_LIMIT: usize = 512;
const OVERFLOW_HEADER_SIZE: usize = 32;

/// Result of validating an entire B+Tree+ from its stable root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegrityReport {
    /// Number of internal levels, including the stable root.
    pub height: usize,
    /// Reachable internal and leaf pages.
    pub pages: usize,
    /// Reachable linked leaves.
    pub leaf_pages: usize,
    /// Physical entry versions, including invisible versions.
    pub entries: usize,
}

/// Persistent MVCC-aware B+Tree+ over a shared buffer pool.
///
/// Descendant nodes are packed copy-on-write and synchronized before one
/// WAL-described update publishes the new tree through a stable internal root.
pub struct BPlusTree<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    transactions: Arc<TransactionManager>,
    root: PageId,
    writer: Mutex<()>,
}

impl<S: PageStore> BPlusTree<S> {
    /// Creates and durably initializes an empty tree.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when pages cannot be allocated, encoded, written,
    /// or synchronized.
    pub fn create(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
    ) -> Result<Self, BTreeError> {
        let capacity = payload_capacity(&pool)?;
        let leaf = pool.allocate(PageType::BTreeLeaf)?;
        let leaf_id = leaf.page_id();
        leaf.write()?.replace_payload(
            &Node::Leaf {
                previous: None,
                next: None,
                entries: Vec::new(),
            }
            .encode(capacity)?,
        )?;
        drop(leaf);

        let root = pool.allocate(PageType::BTreeInternal)?;
        let root_id = root.page_id();
        root.write()?.replace_payload(
            &Node::Internal {
                children: vec![Child {
                    first_key: inline_key(Vec::new()),
                    page_id: leaf_id,
                }],
            }
            .encode(capacity)?,
        )?;
        drop(root);
        pool.flush_pages(&[leaf_id, root_id])?;
        Ok(Self {
            pool,
            transactions,
            root: root_id,
            writer: Mutex::new(()),
        })
    }

    /// Opens and deeply validates a tree at its catalog-owned stable root.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for corruption, wrong page kinds, or I/O failure.
    pub fn open(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        root: PageId,
    ) -> Result<Self, BTreeError> {
        let tree = Self {
            pool,
            transactions,
            root,
            writer: Mutex::new(()),
        };
        tree.check_integrity()?;
        Ok(tree)
    }

    /// Returns the stable catalog root page.
    pub fn root_page(&self) -> PageId {
        self.root
    }

    /// Adds a versioned key/value entry. Duplicate keys are permitted.
    ///
    /// The transaction must be committed before the entry becomes visible.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for inactive transactions, oversized values,
    /// malformed existing pages, or storage/WAL failure.
    pub fn insert(
        &self,
        transaction: Transaction,
        key: &[u8],
        value: &[u8],
    ) -> Result<(), BTreeError> {
        let _writer = self.lock_writer()?;
        self.transactions
            .acquire_page_write(transaction, self.root)?;
        let mut entries = self.load_all_entries()?;
        let stored_key = self.store_key(key)?;
        entries.push(StoredEntry {
            key: stored_key,
            value: value.to_vec(),
            created_tx: transaction.id.0,
            deleted_tx: 0,
        });
        sort_entries(&mut entries);
        self.rebuild_and_publish(transaction, &entries)
    }

    /// Marks one visible exact key/value entry deleted by this transaction.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError::EntryNotFound`] when no matching version is visible.
    pub fn delete(
        &self,
        transaction: Transaction,
        key: &[u8],
        value: &[u8],
    ) -> Result<(), BTreeError> {
        let _writer = self.lock_writer()?;
        self.transactions
            .acquire_page_write(transaction, self.root)?;
        let mut entries = self.load_all_entries()?;
        let mut found = None;
        for (index, entry) in entries.iter().enumerate() {
            if entry.key.bytes == key
                && entry.value == value
                && self.transactions.is_visible(
                    transaction.snapshot,
                    entry.created_tx,
                    entry.deleted_tx,
                )?
            {
                found = Some(index);
                break;
            }
        }
        let entry = entries
            .get_mut(found.ok_or(BTreeError::EntryNotFound)?)
            .ok_or(BTreeError::EntryNotFound)?;
        entry.deleted_tx = transaction.id.0;
        self.rebuild_and_publish(transaction, &entries)
    }

    /// Removes physically obsolete versions and repacks reachable leaf pages.
    ///
    /// Repacking performs deletion-time merge/rebalancing without invalidating
    /// any active snapshot. Unreachable copy-on-write pages are reclaimed by
    /// the database free-space vacuum in the following storage slice.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for an inactive maintenance transaction, invalid
    /// MVCC state, malformed pages, or storage/WAL failure.
    pub fn compact(&self, transaction: Transaction) -> Result<usize, BTreeError> {
        let _writer = self.lock_writer()?;
        self.transactions
            .acquire_page_write(transaction, self.root)?;
        let mut entries = self.load_all_entries()?;
        let original = entries.len();
        let horizon = self.transactions.reclamation_horizon()?;
        let mut retained = Vec::with_capacity(original);
        for entry in entries.drain(..) {
            if !self.transactions.version_reclaimable(
                entry.created_tx,
                entry.deleted_tx,
                horizon,
            )? {
                retained.push(entry);
            }
        }
        let removed = original - retained.len();
        if removed > 0 {
            self.rebuild_and_publish(transaction, &retained)?;
        }
        Ok(removed)
    }

    /// Returns visible values for one key in stable duplicate order.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for malformed tree/overflow pages or poisoned
    /// transaction state.
    pub fn get(&self, snapshot: Snapshot, key: &[u8]) -> Result<Vec<Vec<u8>>, BTreeError> {
        Ok(self
            .range(snapshot, Some(key), None)?
            .into_iter()
            .take_while(|entry| entry.key == key)
            .map(|entry| entry.value)
            .collect())
    }

    /// Scans visible entries in ascending order over `[start, end)`.
    ///
    /// `None` represents an unbounded endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for corrupt search paths, linked leaves, overflow
    /// chains, or transaction state.
    pub fn range(
        &self,
        snapshot: Snapshot,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
    ) -> Result<Vec<IndexEntry>, BTreeError> {
        self.range_limited(snapshot, start, end, usize::MAX)
    }

    /// Scans at most `limit` visible entries in ascending order over `[start, end)`.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::range`].
    pub fn range_limited(
        &self,
        snapshot: Snapshot,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        limit: usize,
    ) -> Result<Vec<IndexEntry>, BTreeError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if start.zip(end).is_some_and(|(start, end)| start > end) {
            return Ok(Vec::new());
        }
        let mut page_id = self.find_leaf(start)?;
        let mut previous = None;
        let mut seen = HashSet::new();
        let mut output = Vec::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::LeafCycle(page_id));
            }
            let node = self.read_node(page_id, PageType::BTreeLeaf)?;
            let Node::Leaf {
                previous: actual_previous,
                next,
                entries,
            } = node
            else {
                return Err(BTreeError::WrongPageType(page_id));
            };
            if previous.is_some() && actual_previous != previous {
                return Err(BTreeError::BrokenLeafLink(page_id));
            }
            for entry in entries {
                if start.is_some_and(|bound| entry.key.bytes.as_slice() < bound) {
                    continue;
                }
                if end.is_some_and(|bound| entry.key.bytes.as_slice() >= bound) {
                    return Ok(output);
                }
                if self
                    .transactions
                    .is_visible(snapshot, entry.created_tx, entry.deleted_tx)?
                {
                    output.push(entry.public());
                    if output.len() == limit {
                        return Ok(output);
                    }
                }
            }
            let Some(next_page) = next else {
                return Ok(output);
            };
            previous = Some(page_id);
            page_id = next_page;
        }
    }

    /// Scans visible entries in descending order over `[start, end)`.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`BPlusTree::range`].
    pub fn range_reverse(
        &self,
        snapshot: Snapshot,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
    ) -> Result<Vec<IndexEntry>, BTreeError> {
        if start.zip(end).is_some_and(|(start, end)| start > end) {
            return Ok(Vec::new());
        }
        let mut page_id = match end {
            Some(bound) => self.find_leaf(Some(bound))?,
            None => self.edge_leaf(true)?,
        };
        let mut expected_next = None;
        let mut seen = HashSet::new();
        let mut output = Vec::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::LeafCycle(page_id));
            }
            let Node::Leaf {
                previous,
                next,
                entries,
            } = self.read_node(page_id, PageType::BTreeLeaf)?
            else {
                return Err(BTreeError::WrongPageType(page_id));
            };
            if expected_next.is_some() && next != expected_next {
                return Err(BTreeError::BrokenLeafLink(page_id));
            }
            for entry in entries.into_iter().rev() {
                if end.is_some_and(|bound| entry.key.bytes.as_slice() >= bound) {
                    continue;
                }
                if start.is_some_and(|bound| entry.key.bytes.as_slice() < bound) {
                    return Ok(output);
                }
                if self
                    .transactions
                    .is_visible(snapshot, entry.created_tx, entry.deleted_tx)?
                {
                    output.push(entry.public());
                }
            }
            let Some(previous_page) = previous else {
                return Ok(output);
            };
            expected_next = Some(page_id);
            page_id = previous_page;
        }
    }

    /// Flushes committed dirty root updates and synchronizes the page store.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when WAL enforcement or storage synchronization
    /// rejects the flush.
    pub fn flush(&self) -> Result<(), BTreeError> {
        self.pool.flush_all()?;
        Ok(())
    }

    /// Deeply validates ordering, balanced depth, child separators, page kinds,
    /// and the bidirectional leaf chain.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] on the first structural or physical failure.
    pub fn check_integrity(&self) -> Result<IntegrityReport, BTreeError> {
        let root = self.read_node(self.root, PageType::BTreeInternal)?;
        let Node::Internal { .. } = root else {
            return Err(BTreeError::WrongPageType(self.root));
        };
        let mut visited = HashSet::new();
        let mut leaves = Vec::new();
        let mut leaf_depth = None;
        self.walk_integrity(
            self.root,
            PageType::BTreeInternal,
            1,
            &mut leaf_depth,
            &mut visited,
            &mut leaves,
        )?;
        let mut total_entries = 0;
        let mut last_entry: Option<StoredEntry> = None;
        for (index, page_id) in leaves.iter().enumerate() {
            let Node::Leaf {
                previous,
                next,
                entries,
            } = self.read_node(*page_id, PageType::BTreeLeaf)?
            else {
                return Err(BTreeError::WrongPageType(*page_id));
            };
            let expected_previous = index.checked_sub(1).map(|at| leaves[at]);
            let expected_next = leaves.get(index + 1).copied();
            if previous != expected_previous || next != expected_next {
                return Err(BTreeError::BrokenLeafLink(*page_id));
            }
            for entry in entries {
                if last_entry
                    .as_ref()
                    .is_some_and(|last| compare_entries(last, &entry).is_gt())
                {
                    return Err(BTreeError::OutOfOrder(*page_id));
                }
                last_entry = Some(entry);
                total_entries += 1;
            }
        }
        Ok(IntegrityReport {
            height: leaf_depth.unwrap_or(1),
            pages: visited.len(),
            leaf_pages: leaves.len(),
            entries: total_entries,
        })
    }

    /// Returns every node and overflow page reachable from the stable root.
    ///
    /// The tree is deeply validated first. The returned IDs are sorted and
    /// unique so callers can compare them directly with a durable ownership
    /// inventory during global reclamation.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] on structural corruption, malformed overflow
    /// chains, cycles, or storage failure.
    pub fn reachable_pages(&self) -> Result<Vec<PageId>, BTreeError> {
        self.check_integrity()?;
        let mut pages = HashSet::new();
        self.collect_reachable(self.root, PageType::BTreeInternal, &mut pages)?;
        let mut pages: Vec<_> = pages.into_iter().collect();
        pages.sort_unstable();
        Ok(pages)
    }

    fn collect_reachable(
        &self,
        page_id: PageId,
        expected: PageType,
        pages: &mut HashSet<PageId>,
    ) -> Result<(), BTreeError> {
        if !pages.insert(page_id) {
            return Ok(());
        }
        let guard = self.pool.pin(page_id)?;
        let read = guard.read()?;
        if read.header()?.page_type != expected {
            return Err(BTreeError::WrongPageType(page_id));
        }
        let node = Node::decode(read.payload()?)?;
        drop(read);
        drop(guard);
        match node {
            Node::Leaf { entries, .. } => {
                for entry in entries {
                    if let Some(first) = entry.key.overflow {
                        self.collect_overflow_pages(first, pages)?;
                    }
                }
            }
            Node::Internal { children } => {
                for child in children {
                    if let Some(first) = child.first_key.overflow {
                        self.collect_overflow_pages(first, pages)?;
                    }
                    let child_type = self.page_type(child.page_id)?;
                    self.collect_reachable(child.page_id, child_type, pages)?;
                }
            }
        }
        Ok(())
    }

    fn collect_overflow_pages(
        &self,
        first_page: PageId,
        pages: &mut HashSet<PageId>,
    ) -> Result<(), BTreeError> {
        if pages.contains(&first_page) {
            return Ok(());
        }
        let mut page_id = first_page;
        let mut chain = Vec::new();
        let mut chain_ids = HashSet::new();
        loop {
            if !chain_ids.insert(page_id) {
                return Err(BTreeError::OverflowCycle(page_id));
            }
            let guard = self.pool.pin(page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Overflow {
                return Err(BTreeError::WrongPageType(page_id));
            }
            let payload = read.payload()?.to_vec();
            if payload.len() < OVERFLOW_HEADER_SIZE {
                return Err(BTreeError::Overflow(OverflowError::Truncated));
            }
            let next = u64::from_le_bytes(
                payload[8..16]
                    .try_into()
                    .map_err(|_| OverflowError::Truncated)?,
            );
            chain.push((page_id, payload));
            if next == 0 {
                break;
            }
            page_id = PageId(next);
        }
        let references: Vec<_> = chain
            .iter()
            .map(|(id, payload)| (*id, payload.as_slice()))
            .collect();
        decode_overflow_chain(&references)?;
        pages.extend(chain.into_iter().map(|(id, _)| id));
        Ok(())
    }

    fn rebuild_and_publish(
        &self,
        transaction: Transaction,
        entries: &[StoredEntry],
    ) -> Result<(), BTreeError> {
        let capacity = payload_capacity(&self.pool)?;
        let groups = pack_leaf_entries(entries, capacity)?;
        let mut new_pages = Vec::new();
        let mut leaf_ids = Vec::with_capacity(groups.len());
        for _ in &groups {
            let guard = self.pool.allocate(PageType::BTreeLeaf)?;
            leaf_ids.push(guard.page_id());
        }
        let mut level = Vec::with_capacity(groups.len());
        for (index, group) in groups.into_iter().enumerate() {
            let page_id = leaf_ids[index];
            self.initialize_node(
                page_id,
                &Node::Leaf {
                    previous: index.checked_sub(1).map(|at| leaf_ids[at]),
                    next: leaf_ids.get(index + 1).copied(),
                    entries: group.clone(),
                },
            )?;
            new_pages.push(page_id);
            level.push(Child {
                first_key: group
                    .first()
                    .map_or_else(|| inline_key(Vec::new()), |entry| entry.key.clone()),
                page_id,
            });
        }

        let root_payload = loop {
            let root_node = Node::Internal {
                children: level.clone(),
            };
            match root_node.encode(capacity) {
                Ok(payload) => break payload,
                Err(NodeError::EntryTooLarge) => {
                    let groups = pack_internal_children(&level, capacity)?;
                    let mut next_level = Vec::with_capacity(groups.len());
                    for group in groups {
                        let guard = self.pool.allocate(PageType::BTreeInternal)?;
                        let page_id = guard.page_id();
                        drop(guard);
                        self.initialize_node(
                            page_id,
                            &Node::Internal {
                                children: group.clone(),
                            },
                        )?;
                        new_pages.push(page_id);
                        next_level.push(Child {
                            first_key: group[0].first_key.clone(),
                            page_id,
                        });
                    }
                    if next_level.len() >= level.len() {
                        return Err(BTreeError::EntryTooLarge);
                    }
                    level = next_level;
                }
                Err(error) => return Err(error.into()),
            }
        };

        self.pool.flush_pages(&new_pages)?;
        let root_guard = self.pool.pin(self.root)?;
        let old_payload = root_guard.read()?.payload()?.to_vec();
        if old_payload.len() != root_payload.len() {
            return Err(BTreeError::NonCanonicalRoot);
        }
        let lsn = self.transactions.log_page_delta(
            transaction,
            self.root.0,
            RecordType::Update,
            &PageDelta {
                offset: 0,
                redo: root_payload.clone(),
                undo: old_payload,
            },
        )?;
        root_guard
            .write()?
            .replace_payload_at_lsn(&root_payload, lsn.0)?;
        Ok(())
    }

    fn initialize_node(&self, page_id: PageId, node: &Node) -> Result<(), BTreeError> {
        let capacity = payload_capacity(&self.pool)?;
        let guard = self.pool.pin(page_id)?;
        guard.write()?.replace_payload(&node.encode(capacity)?)?;
        Ok(())
    }

    fn find_leaf(&self, key: Option<&[u8]>) -> Result<PageId, BTreeError> {
        let mut page_id = self.root;
        let mut expected = PageType::BTreeInternal;
        let mut seen = HashSet::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::PageCycle(page_id));
            }
            match self.read_node(page_id, expected)? {
                Node::Leaf { .. } => return Ok(page_id),
                Node::Internal { children } => {
                    let index = key.map_or(0, |target| {
                        children
                            .iter()
                            .skip(1)
                            .take_while(|child| child.first_key.bytes.as_slice() < target)
                            .count()
                    });
                    page_id = children
                        .get(index)
                        .ok_or(BTreeError::InvalidChild(page_id))?
                        .page_id;
                    expected = self.page_type(page_id)?;
                    if !matches!(expected, PageType::BTreeInternal | PageType::BTreeLeaf) {
                        return Err(BTreeError::WrongPageType(page_id));
                    }
                }
            }
        }
    }

    fn edge_leaf(&self, rightmost: bool) -> Result<PageId, BTreeError> {
        let mut page_id = self.root;
        let mut expected = PageType::BTreeInternal;
        let mut seen = HashSet::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::PageCycle(page_id));
            }
            match self.read_node(page_id, expected)? {
                Node::Leaf { .. } => return Ok(page_id),
                Node::Internal { children } => {
                    page_id = if rightmost {
                        children.last()
                    } else {
                        children.first()
                    }
                    .ok_or(BTreeError::InvalidChild(page_id))?
                    .page_id;
                    expected = self.page_type(page_id)?;
                    if !matches!(expected, PageType::BTreeInternal | PageType::BTreeLeaf) {
                        return Err(BTreeError::WrongPageType(page_id));
                    }
                }
            }
        }
    }

    fn load_all_entries(&self) -> Result<Vec<StoredEntry>, BTreeError> {
        let mut page_id = self.find_leaf(None)?;
        let mut previous = None;
        let mut seen = HashSet::new();
        let mut output = Vec::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::LeafCycle(page_id));
            }
            let Node::Leaf {
                previous: actual_previous,
                next,
                entries,
            } = self.read_node(page_id, PageType::BTreeLeaf)?
            else {
                return Err(BTreeError::WrongPageType(page_id));
            };
            if actual_previous != previous {
                return Err(BTreeError::BrokenLeafLink(page_id));
            }
            output.extend(entries);
            let Some(next_page) = next else {
                break;
            };
            previous = Some(page_id);
            page_id = next_page;
        }
        if output
            .windows(2)
            .any(|pair| compare_entries(&pair[0], &pair[1]).is_gt())
        {
            return Err(BTreeError::OutOfOrder(page_id));
        }
        Ok(output)
    }

    fn read_node(&self, page_id: PageId, expected: PageType) -> Result<Node, BTreeError> {
        let guard = self.pool.pin(page_id)?;
        let read = guard.read()?;
        let header = read.header()?;
        if header.page_type != expected {
            return Err(BTreeError::WrongPageType(page_id));
        }
        let mut node = Node::decode(read.payload()?)?;
        drop(read);
        self.hydrate_node(&mut node)?;
        Ok(node)
    }

    fn hydrate_node(&self, node: &mut Node) -> Result<(), BTreeError> {
        match node {
            Node::Leaf { entries, .. } => {
                for entry in entries {
                    self.hydrate_key(&mut entry.key)?;
                }
            }
            Node::Internal { children } => {
                for child in children.iter_mut().skip(1) {
                    self.hydrate_key(&mut child.first_key)?;
                }
            }
        }
        Ok(())
    }

    fn hydrate_key(&self, key: &mut StoredKey) -> Result<(), BTreeError> {
        let Some(first_page) = key.overflow else {
            return Ok(());
        };
        if !key.bytes.is_empty() {
            return Ok(());
        }
        let mut page_id = first_page;
        let mut pages = Vec::new();
        let mut seen = HashSet::new();
        loop {
            if !seen.insert(page_id) {
                return Err(BTreeError::OverflowCycle(page_id));
            }
            let guard = self.pool.pin(page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Overflow {
                return Err(BTreeError::WrongPageType(page_id));
            }
            let payload = read.payload()?.to_vec();
            if payload.len() < OVERFLOW_HEADER_SIZE {
                return Err(BTreeError::Overflow(OverflowError::Truncated));
            }
            let next = u64::from_le_bytes(
                payload[8..16]
                    .try_into()
                    .map_err(|_| OverflowError::Truncated)?,
            );
            pages.push((page_id, payload));
            if next == 0 {
                break;
            }
            page_id = PageId(next);
        }
        let references: Vec<_> = pages
            .iter()
            .map(|(page_id, payload)| (*page_id, payload.as_slice()))
            .collect();
        let bytes = decode_overflow_chain(&references)?;
        if key.overflow_length != Some(bytes.len()) {
            return Err(BTreeError::OverflowLengthMismatch(first_page));
        }
        key.bytes = bytes;
        Ok(())
    }

    fn store_key(&self, key: &[u8]) -> Result<StoredKey, BTreeError> {
        if key.len() <= INLINE_KEY_LIMIT {
            return Ok(inline_key(key.to_vec()));
        }
        let capacity = payload_capacity(&self.pool)?;
        let chunk_capacity = capacity
            .checked_sub(OVERFLOW_HEADER_SIZE)
            .filter(|size| *size > 0)
            .ok_or(OverflowError::PageTooSmall(capacity))?;
        let page_count = key.len().div_ceil(chunk_capacity).max(1);
        let mut page_ids = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            page_ids.push(self.pool.allocate(PageType::Overflow)?.page_id());
        }
        let payloads = encode_overflow_chain(key, capacity, &page_ids)?;
        for (page_id, payload) in page_ids.iter().copied().zip(payloads) {
            let guard = self.pool.pin(page_id)?;
            guard.write()?.replace_payload(&payload)?;
        }
        self.pool.flush_pages(&page_ids)?;
        Ok(StoredKey {
            bytes: key.to_vec(),
            overflow: page_ids.first().copied(),
            overflow_length: Some(key.len()),
        })
    }

    fn walk_integrity(
        &self,
        page_id: PageId,
        expected: PageType,
        depth: usize,
        leaf_depth: &mut Option<usize>,
        visited: &mut HashSet<PageId>,
        leaves: &mut Vec<PageId>,
    ) -> Result<Option<StoredKey>, BTreeError> {
        if !visited.insert(page_id) {
            return Err(BTreeError::PageCycle(page_id));
        }
        match self.read_node(page_id, expected)? {
            Node::Leaf { entries, .. } => {
                if leaf_depth.is_some_and(|known| known != depth) {
                    return Err(BTreeError::UnbalancedDepth(page_id));
                }
                *leaf_depth = Some(depth);
                if entries
                    .windows(2)
                    .any(|pair| compare_entries(&pair[0], &pair[1]).is_gt())
                {
                    return Err(BTreeError::OutOfOrder(page_id));
                }
                let first = entries.first().map(|entry| entry.key.clone());
                leaves.push(page_id);
                Ok(first)
            }
            Node::Internal { children } => {
                let mut prior_separator: Option<&[u8]> = None;
                let mut first_key = None;
                for (index, child) in children.iter().enumerate() {
                    if index > 0 {
                        if prior_separator
                            .is_some_and(|prior| prior > child.first_key.bytes.as_slice())
                        {
                            return Err(BTreeError::OutOfOrder(page_id));
                        }
                        prior_separator = Some(&child.first_key.bytes);
                    }
                    let child_type = self.page_type(child.page_id)?;
                    if !matches!(child_type, PageType::BTreeInternal | PageType::BTreeLeaf) {
                        return Err(BTreeError::WrongPageType(child.page_id));
                    }
                    let actual_first = self.walk_integrity(
                        child.page_id,
                        child_type,
                        depth + 1,
                        leaf_depth,
                        visited,
                        leaves,
                    )?;
                    if index == 0 {
                        first_key = actual_first;
                    } else if actual_first.as_ref() != Some(&child.first_key) {
                        return Err(BTreeError::SeparatorMismatch(child.page_id));
                    }
                }
                Ok(first_key)
            }
        }
    }

    fn page_type(&self, page_id: PageId) -> Result<PageType, BTreeError> {
        Ok(self.pool.pin(page_id)?.read()?.header()?.page_type)
    }

    fn lock_writer(&self) -> Result<MutexGuard<'_, ()>, BTreeError> {
        self.writer
            .lock()
            .map_err(|_| BTreeError::Poisoned("B+Tree writer"))
    }
}

/// Unique durable mapping from logical row IDs to heap page/slot locations.
pub struct RowDirectory<S: PageStore> {
    tree: BPlusTree<S>,
    transactions: Arc<TransactionManager>,
}

impl<S: PageStore> RowDirectory<S> {
    /// Creates an empty durable row directory.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when tree initialization fails.
    pub fn create(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
    ) -> Result<Self, BTreeError> {
        Ok(Self {
            tree: BPlusTree::create(pool, Arc::clone(&transactions))?,
            transactions,
        })
    }

    /// Opens an existing row directory.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when deep validation fails.
    pub fn open(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        root: PageId,
    ) -> Result<Self, BTreeError> {
        Ok(Self {
            tree: BPlusTree::open(pool, Arc::clone(&transactions), root)?,
            transactions,
        })
    }

    /// Returns the stable root stored by the owning catalog object.
    pub fn root_page(&self) -> PageId {
        self.tree.root_page()
    }

    /// Adds a row location under first-updater-wins ownership.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for write conflicts or tree mutation failure.
    pub fn insert(
        &self,
        transaction: Transaction,
        row_id: RowId,
        location: RowLocation,
    ) -> Result<(), BTreeError> {
        self.transactions.acquire_write(transaction, row_id)?;
        self.tree
            .insert(transaction, &row_key(row_id), &encode_location(location))
    }

    /// Replaces the visible physical location while retaining logical identity.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when the row is absent, conflicted, or storage fails.
    pub fn relocate(
        &self,
        transaction: Transaction,
        row_id: RowId,
        location: RowLocation,
    ) -> Result<(), BTreeError> {
        self.transactions.acquire_write(transaction, row_id)?;
        let old = self.resolve(transaction.snapshot, row_id)?;
        self.tree
            .delete(transaction, &row_key(row_id), &encode_location(old))?;
        self.tree
            .insert(transaction, &row_key(row_id), &encode_location(location))
    }

    /// Marks the visible row-directory entry deleted.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when the row is absent, conflicted, or storage fails.
    pub fn remove(&self, transaction: Transaction, row_id: RowId) -> Result<(), BTreeError> {
        self.transactions.acquire_write(transaction, row_id)?;
        let old = self.resolve(transaction.snapshot, row_id)?;
        self.tree
            .delete(transaction, &row_key(row_id), &encode_location(old))
    }

    /// Resolves one visible logical row identity.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when no version or multiple versions are visible,
    /// or when location bytes are malformed.
    pub fn resolve(&self, snapshot: Snapshot, row_id: RowId) -> Result<RowLocation, BTreeError> {
        let values = self.tree.get(snapshot, &row_key(row_id))?;
        match values.as_slice() {
            [] => Err(BTreeError::RowNotFound(row_id)),
            [value] => decode_location(value),
            _ => Err(BTreeError::DuplicateVisibleRow(row_id)),
        }
    }

    /// Scans every snapshot-visible logical row and location in row-ID order.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for malformed keys/locations, duplicate visible
    /// versions, corrupt links, or transaction-state failure.
    pub fn visible_rows(
        &self,
        snapshot: Snapshot,
    ) -> Result<Vec<(RowId, RowLocation)>, BTreeError> {
        let entries = self.tree.range(snapshot, None, None)?;
        let mut rows = Vec::with_capacity(entries.len());
        let mut previous = None;
        for entry in entries {
            let raw = u64::from_be_bytes(
                entry
                    .key
                    .as_slice()
                    .try_into()
                    .map_err(|_| BTreeError::InvalidRowKey)?,
            );
            let row_id = RowId::new(raw).ok_or(BTreeError::InvalidRowKey)?;
            if previous == Some(row_id) {
                return Err(BTreeError::DuplicateVisibleRow(row_id));
            }
            rows.push((row_id, decode_location(&entry.value)?));
            previous = Some(row_id);
        }
        Ok(rows)
    }

    /// Scans at most `limit` visible rows strictly after `after` in row-ID order.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::visible_rows`].
    pub fn visible_rows_after(
        &self,
        snapshot: Snapshot,
        after: Option<RowId>,
        limit: usize,
    ) -> Result<Vec<(RowId, RowLocation)>, BTreeError> {
        if limit == 0 || after.is_some_and(|row_id| row_id.get() == u64::MAX) {
            return Ok(Vec::new());
        }
        let start = after.map(|row_id| (row_id.get() + 1).to_be_bytes());
        let validation_limit = limit.saturating_add(1);
        let entries = self.tree.range_limited(
            snapshot,
            start.as_ref().map(<[u8; 8]>::as_slice),
            None,
            validation_limit,
        )?;
        let mut rows = Vec::with_capacity(entries.len().min(limit));
        let mut previous = None;
        for entry in entries {
            let raw = u64::from_be_bytes(
                entry
                    .key
                    .as_slice()
                    .try_into()
                    .map_err(|_| BTreeError::InvalidRowKey)?,
            );
            let row_id = RowId::new(raw).ok_or(BTreeError::InvalidRowKey)?;
            if previous == Some(row_id) {
                return Err(BTreeError::DuplicateVisibleRow(row_id));
            }
            if rows.len() == limit {
                break;
            }
            rows.push((row_id, decode_location(&entry.value)?));
            previous = Some(row_id);
        }
        Ok(rows)
    }

    /// Removes obsolete location versions below the safe snapshot horizon.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for invalid transaction state, corrupt pages, or
    /// WAL/storage failure.
    pub fn compact(&self, transaction: Transaction) -> Result<usize, BTreeError> {
        self.tree.compact(transaction)
    }

    /// Flushes committed row-directory root changes.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when durable storage rejects the flush.
    pub fn flush(&self) -> Result<(), BTreeError> {
        self.tree.flush()
    }

    /// Deeply validates the underlying index.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] on physical or structural corruption.
    pub fn check_integrity(&self) -> Result<IntegrityReport, BTreeError> {
        self.tree.check_integrity()
    }

    /// Returns the complete physical page graph owned by this directory.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] when the underlying tree or an overflow chain is corrupt.
    pub fn reachable_pages(&self) -> Result<Vec<PageId>, BTreeError> {
        self.tree.reachable_pages()
    }

    /// Returns every heap location retained by any physical MVCC directory version.
    ///
    /// This deliberately ignores snapshot visibility. Catalog recovery uses
    /// the conservative set to reconstruct heap-page ownership without a
    /// caller-maintained page list.
    ///
    /// # Errors
    ///
    /// Returns [`BTreeError`] for malformed locations or corrupt leaf links.
    pub fn physical_locations(&self) -> Result<Vec<RowLocation>, BTreeError> {
        self.tree
            .load_all_entries()?
            .iter()
            .map(|entry| decode_location(&entry.value))
            .collect()
    }
}

fn payload_capacity<S: PageStore>(pool: &BufferPool<S>) -> Result<usize, BTreeError> {
    pool.page_size()?
        .checked_sub(PAGE_HEADER_SIZE)
        .ok_or(BTreeError::InvalidPageSize)
}

fn inline_key(bytes: Vec<u8>) -> StoredKey {
    StoredKey {
        bytes,
        overflow: None,
        overflow_length: None,
    }
}

fn sort_entries(entries: &mut [StoredEntry]) {
    entries.sort_by(compare_entries);
}

fn compare_entries(left: &StoredEntry, right: &StoredEntry) -> std::cmp::Ordering {
    left.key
        .bytes
        .cmp(&right.key.bytes)
        .then_with(|| left.value.cmp(&right.value))
        .then_with(|| left.created_tx.cmp(&right.created_tx))
        .then_with(|| left.deleted_tx.cmp(&right.deleted_tx))
}

fn pack_leaf_entries(
    entries: &[StoredEntry],
    capacity: usize,
) -> Result<Vec<Vec<StoredEntry>>, BTreeError> {
    let mut groups = Vec::new();
    let mut current = Vec::new();
    for entry in entries {
        let mut candidate = current.clone();
        candidate.push(entry.clone());
        let node = Node::Leaf {
            previous: None,
            next: None,
            entries: candidate.clone(),
        };
        match node.encode(capacity) {
            Ok(_) => current = candidate,
            Err(NodeError::EntryTooLarge) if !current.is_empty() => {
                groups.push(current);
                current = vec![entry.clone()];
                Node::Leaf {
                    previous: None,
                    next: None,
                    entries: current.clone(),
                }
                .encode(capacity)
                .map_err(|_| BTreeError::EntryTooLarge)?;
            }
            Err(NodeError::EntryTooLarge) => return Err(BTreeError::EntryTooLarge),
            Err(error) => return Err(error.into()),
        }
    }
    if current.is_empty() && groups.is_empty() {
        groups.push(Vec::new());
    } else if !current.is_empty() {
        groups.push(current);
    }
    Ok(groups)
}

fn pack_internal_children(
    children: &[Child],
    capacity: usize,
) -> Result<Vec<Vec<Child>>, BTreeError> {
    let mut groups = Vec::new();
    let mut current = Vec::new();
    for child in children {
        let mut candidate = current.clone();
        candidate.push(child.clone());
        match (Node::Internal {
            children: candidate.clone(),
        })
        .encode(capacity)
        {
            Ok(_) => current = candidate,
            Err(NodeError::EntryTooLarge) if !current.is_empty() => {
                groups.push(current);
                current = vec![child.clone()];
            }
            Err(NodeError::EntryTooLarge) => return Err(BTreeError::EntryTooLarge),
            Err(error) => return Err(error.into()),
        }
    }
    if !current.is_empty() {
        groups.push(current);
    }
    Ok(groups)
}

fn row_key(row_id: RowId) -> [u8; 8] {
    row_id.get().to_be_bytes()
}

fn encode_location(location: RowLocation) -> [u8; 10] {
    let mut bytes = [0_u8; 10];
    bytes[..8].copy_from_slice(&location.page_id.0.to_le_bytes());
    bytes[8..].copy_from_slice(&location.slot_id.0.to_le_bytes());
    bytes
}

fn decode_location(bytes: &[u8]) -> Result<RowLocation, BTreeError> {
    if bytes.len() != 10 {
        return Err(BTreeError::InvalidRowLocation);
    }
    Ok(RowLocation {
        page_id: PageId(u64::from_le_bytes(
            bytes[..8]
                .try_into()
                .map_err(|_| BTreeError::InvalidRowLocation)?,
        )),
        slot_id: SlotId(u16::from_le_bytes(
            bytes[8..]
                .try_into()
                .map_err(|_| BTreeError::InvalidRowLocation)?,
        )),
    })
}

/// Persistent B+Tree+, overflow-key, or row-directory failure.
#[derive(Debug)]
pub enum BTreeError {
    /// Buffer or backing-store failure.
    Buffer(BufferError),
    /// Generic physical-page validation failure.
    Page(coheryn_page::PageError),
    /// Node codec or validation failure.
    Node(NodeError),
    /// Overflow-key chain failure.
    Overflow(OverflowError),
    /// Transaction or WAL failure.
    Transaction(TransactionError),
    /// One entry cannot fit even with overflow-key storage.
    EntryTooLarge,
    /// Exact visible key/value entry is absent.
    EntryNotFound,
    /// Stable root does not have the canonical fixed-capacity payload.
    NonCanonicalRoot,
    /// Page has a type incompatible with its tree position.
    WrongPageType(PageId),
    /// Tree contains a child-reference cycle or duplicate ownership.
    PageCycle(PageId),
    /// Linked leaves contain a cycle.
    LeafCycle(PageId),
    /// Leaf predecessor/successor references disagree.
    BrokenLeafLink(PageId),
    /// Entries or separators are not ordered.
    OutOfOrder(PageId),
    /// Internal separator does not equal its child's first key.
    SeparatorMismatch(PageId),
    /// Internal node references no valid selected child.
    InvalidChild(PageId),
    /// Leaves occur at different depths.
    UnbalancedDepth(PageId),
    /// Overflow chain repeats a page.
    OverflowCycle(PageId),
    /// Overflow reference length disagrees with its chain.
    OverflowLengthMismatch(PageId),
    /// Physical page cannot contain a B+Tree payload.
    InvalidPageSize,
    /// Row-directory location bytes are malformed.
    InvalidRowLocation,
    /// Row-directory key bytes are malformed or use reserved row ID zero.
    InvalidRowKey,
    /// Logical row has no visible directory entry.
    RowNotFound(RowId),
    /// Logical row has multiple visible locations.
    DuplicateVisibleRow(RowId),
    /// Synchronization primitive was poisoned.
    Poisoned(&'static str),
}

impl fmt::Display for BTreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::Node(source) => source.fmt(formatter),
            Self::Overflow(source) => source.fmt(formatter),
            Self::Transaction(source) => source.fmt(formatter),
            Self::EntryTooLarge => write!(formatter, "B+Tree value exceeds leaf capacity"),
            Self::EntryNotFound => write!(formatter, "B+Tree entry was not found"),
            Self::NonCanonicalRoot => write!(formatter, "B+Tree root payload is not canonical"),
            Self::WrongPageType(page) => write!(formatter, "wrong B+Tree page type at {}", page.0),
            Self::PageCycle(page) => write!(formatter, "B+Tree page cycle at {}", page.0),
            Self::LeafCycle(page) => write!(formatter, "B+Tree leaf cycle at {}", page.0),
            Self::BrokenLeafLink(page) => write!(formatter, "broken leaf link at {}", page.0),
            Self::OutOfOrder(page) => {
                write!(formatter, "out-of-order B+Tree entries at {}", page.0)
            }
            Self::SeparatorMismatch(page) => {
                write!(formatter, "B+Tree separator mismatch for child {}", page.0)
            }
            Self::InvalidChild(page) => write!(formatter, "invalid child selection at {}", page.0),
            Self::UnbalancedDepth(page) => write!(formatter, "unbalanced leaf depth at {}", page.0),
            Self::OverflowCycle(page) => write!(formatter, "overflow-key cycle at {}", page.0),
            Self::OverflowLengthMismatch(page) => {
                write!(formatter, "overflow-key length mismatch at {}", page.0)
            }
            Self::InvalidPageSize => write!(formatter, "invalid B+Tree physical page size"),
            Self::InvalidRowLocation => write!(formatter, "invalid durable row location"),
            Self::InvalidRowKey => write!(formatter, "invalid durable row key"),
            Self::RowNotFound(row) => write!(formatter, "row {row} is absent from the directory"),
            Self::DuplicateVisibleRow(row) => {
                write!(formatter, "row {row} has multiple visible locations")
            }
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
        }
    }
}

impl Error for BTreeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Page(source) => Some(source),
            Self::Node(source) => Some(source),
            Self::Overflow(source) => Some(source),
            Self::Transaction(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for BTreeError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<coheryn_page::PageError> for BTreeError {
    fn from(value: coheryn_page::PageError) -> Self {
        Self::Page(value)
    }
}
impl From<NodeError> for BTreeError {
    fn from(value: NodeError) -> Self {
        Self::Node(value)
    }
}
impl From<OverflowError> for BTreeError {
    fn from(value: OverflowError) -> Self {
        Self::Overflow(value)
    }
}
impl From<TransactionError> for BTreeError {
    fn from(value: TransactionError) -> Self {
        Self::Transaction(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_mvcc::{execute_recovery, IsolationLevel, WalProtectedStore};
    use coheryn_page::{encode_page, validate_page, PageHeader};
    use coheryn_storage::{CreateOptions, DatabaseFile, PageSize, StorageError};
    use coheryn_wal::{Wal, WalOptions};
    use tempfile::{tempdir, TempDir};

    type TestStore = WalProtectedStore<DatabaseFile>;

    struct MemoryStore {
        page_size: usize,
        pages: Vec<Vec<u8>>,
    }

    impl MemoryStore {
        fn new(page_size: usize) -> Self {
            let pages = (0..2)
                .map(|page_id| {
                    encode_page(
                        page_size,
                        PageHeader::new(PageType::Catalog, PageId(page_id), 0, 0, 0, 0),
                        &[],
                    )
                    .unwrap()
                })
                .collect();
            Self { page_size, pages }
        }
    }

    impl PageStore for MemoryStore {
        fn page_size(&self) -> usize {
            self.page_size
        }

        fn page_count(&self) -> u64 {
            u64::try_from(self.pages.len()).unwrap()
        }

        fn read_page(&mut self, page_id: PageId) -> Result<Vec<u8>, StorageError> {
            self.pages
                .get(usize::try_from(page_id.0).unwrap_or(usize::MAX))
                .cloned()
                .ok_or(StorageError::PageOutOfBounds {
                    page_id,
                    page_count: self.page_count(),
                })
        }

        fn write_page(&mut self, page_id: PageId, page: &[u8]) -> Result<(), StorageError> {
            validate_page(page, Some(page_id))?;
            let page_count = self.page_count();
            let target = self
                .pages
                .get_mut(usize::try_from(page_id.0).unwrap_or(usize::MAX))
                .ok_or(StorageError::PageOutOfBounds {
                    page_id,
                    page_count,
                })?;
            *target = page.to_vec();
            Ok(())
        }

        fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
            let page_id = PageId(self.page_count());
            self.pages.push(encode_page(
                self.page_size,
                PageHeader::new(page_type, page_id, 0, 0, 0, 0),
                &[],
            )?);
            Ok(page_id)
        }

        fn sync_pages(&mut self) -> Result<(), StorageError> {
            Ok(())
        }
    }

    fn setup(
        directory: &TempDir,
        name: &str,
    ) -> (
        Arc<BufferPool<TestStore>>,
        Arc<TransactionManager>,
        Arc<Mutex<Wal>>,
    ) {
        let database = DatabaseFile::create(
            directory.path().join(format!("{name}.coh")),
            CreateOptions {
                page_size: PageSize::KiB4,
                feature_bits: 0,
            },
        )
        .unwrap();
        let wal = Arc::new(Mutex::new(
            Wal::create(
                directory.path().join(format!("{name}.coh-wal")),
                database.metadata().database_uuid,
                WalOptions::default(),
            )
            .unwrap(),
        ));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let store = WalProtectedStore::new(database, Arc::clone(&wal));
        let pool = Arc::new(BufferPool::new(store, 16).unwrap());
        (pool, transactions, wal)
    }

    #[test]
    fn duplicates_ranges_and_deletes_follow_snapshot_visibility() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "visibility");
        let tree = BPlusTree::create(pool, Arc::clone(&transactions)).unwrap();
        let old_snapshot = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        tree.insert(writer, b"beta", b"2").unwrap();
        tree.insert(writer, b"alpha", b"1").unwrap();
        tree.insert(writer, b"beta", b"3").unwrap();
        assert_eq!(tree.get(writer.snapshot, b"beta").unwrap().len(), 2);
        transactions.commit(writer).unwrap();
        assert!(tree.get(old_snapshot.snapshot, b"beta").unwrap().is_empty());
        transactions.abort(old_snapshot).unwrap();

        let before_delete = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let deleter = transactions.begin(IsolationLevel::Snapshot).unwrap();
        tree.delete(deleter, b"beta", b"2").unwrap();
        assert_eq!(
            tree.get(deleter.snapshot, b"beta").unwrap(),
            vec![b"3".to_vec()]
        );
        transactions.commit(deleter).unwrap();
        assert_eq!(tree.get(before_delete.snapshot, b"beta").unwrap().len(), 2);
        transactions.abort(before_delete).unwrap();

        let compactor = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(tree.compact(compactor).unwrap(), 1);
        transactions.commit(compactor).unwrap();
        assert_eq!(tree.check_integrity().unwrap().entries, 2);

        let later = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let ascending = tree.range(later.snapshot, None, None).unwrap();
        assert_eq!(
            ascending
                .iter()
                .map(|entry| entry.key.as_slice())
                .collect::<Vec<_>>(),
            vec![b"alpha".as_slice(), b"beta".as_slice()]
        );
        let descending = tree.range_reverse(later.snapshot, None, None).unwrap();
        assert_eq!(descending[0].key, b"beta");
        transactions.abort(later).unwrap();
    }

    #[test]
    fn root_update_chain_uses_first_writer_ownership() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "root-owner");
        let tree = BPlusTree::create(pool, Arc::clone(&transactions)).unwrap();
        let first = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let second = transactions.begin(IsolationLevel::Snapshot).unwrap();
        tree.insert(first, b"a", b"1").unwrap();
        assert!(matches!(
            tree.insert(second, b"b", b"2"),
            Err(BTreeError::Transaction(
                TransactionError::PageWriteConflict(_)
            ))
        ));
        transactions.commit(first).unwrap();
        tree.insert(second, b"b", b"2").unwrap();
        transactions.commit(second).unwrap();
    }

    #[test]
    fn packed_splits_overflow_keys_and_reopen_preserve_order() {
        let directory = tempdir().unwrap();
        let database_path = directory.path().join("packed.coh");
        let wal_path = directory.path().join("packed.coh-wal");
        let (pool, transactions, wal) = setup(&directory, "packed");
        let tree = BPlusTree::create(Arc::clone(&pool), Arc::clone(&transactions)).unwrap();
        let root = tree.root_page();
        for index in 0..71_u16 {
            let number = (index * 37) % 71;
            let key = format!("key:{number:04}");
            let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
            tree.insert(
                transaction,
                key.as_bytes(),
                &[u8::try_from(number).unwrap(); 180],
            )
            .unwrap();
            transactions.commit(transaction).unwrap();
        }
        let overflow_key = vec![b'x'; 9_000];
        let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
        tree.insert(transaction, &overflow_key, b"overflow")
            .unwrap();
        transactions.commit(transaction).unwrap();
        let report = tree.check_integrity().unwrap();
        assert!(report.leaf_pages > 1);
        assert_eq!(report.entries, 72);
        let reachable = tree.reachable_pages().unwrap();
        assert!(reachable.contains(&root));
        assert!(reachable.len() > report.pages);
        tree.flush().unwrap();
        drop(tree);
        drop(pool);
        drop(transactions);
        let database_uuid = wal.lock().unwrap().database_uuid();
        drop(wal);

        let database = DatabaseFile::open(database_path).unwrap();
        let (wal, _) = Wal::open(wal_path, database_uuid).unwrap();
        let wal = Arc::new(Mutex::new(wal));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let pool = Arc::new(BufferPool::new(WalProtectedStore::new(database, wal), 8).unwrap());
        let reopened = BPlusTree::open(pool, Arc::clone(&transactions), root).unwrap();
        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            reopened.get(reader.snapshot, &overflow_key).unwrap(),
            vec![b"overflow".to_vec()]
        );
        let keys = reopened
            .range(reader.snapshot, None, Some(b"key:9999"))
            .unwrap();
        assert_eq!(keys.len(), 71);
        assert!(keys.windows(2).all(|pair| pair[0].key <= pair[1].key));
        transactions.abort(reader).unwrap();
    }

    #[test]
    fn committed_root_switch_is_recovered_when_data_page_was_not_flushed() {
        let directory = tempdir().unwrap();
        let database_path = directory.path().join("crash.coh");
        let wal_path = directory.path().join("crash.coh-wal");
        let (pool, transactions, wal) = setup(&directory, "crash");
        let tree = BPlusTree::create(Arc::clone(&pool), Arc::clone(&transactions)).unwrap();
        let root = tree.root_page();
        let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
        tree.insert(transaction, b"durable", b"row").unwrap();
        transactions.commit(transaction).unwrap();
        let database_uuid = wal.lock().unwrap().database_uuid();
        drop(tree);
        drop(pool);
        drop(transactions);
        drop(wal);

        let mut database = DatabaseFile::open(database_path).unwrap();
        let (mut wal, _) = Wal::open(wal_path, database_uuid).unwrap();
        let recovery = execute_recovery(&mut database, &mut wal).unwrap();
        assert_eq!(recovery.redo_applied, 1);
        let wal = Arc::new(Mutex::new(wal));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let pool = Arc::new(BufferPool::new(WalProtectedStore::new(database, wal), 8).unwrap());
        let reopened = BPlusTree::open(pool, Arc::clone(&transactions), root).unwrap();
        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            reopened.get(reader.snapshot, b"durable").unwrap(),
            vec![b"row".to_vec()]
        );
        transactions.abort(reader).unwrap();
    }

    #[test]
    fn row_directory_relocates_without_changing_logical_identity() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "directory");
        let directory_index = RowDirectory::create(pool, Arc::clone(&transactions)).unwrap();
        let row_id = RowId::new(42).unwrap();
        let first = RowLocation {
            page_id: PageId(20),
            slot_id: SlotId(3),
        };
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        directory_index.insert(writer, row_id, first).unwrap();
        transactions.commit(writer).unwrap();

        let old_reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let mover = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let second = RowLocation {
            page_id: PageId(27),
            slot_id: SlotId(9),
        };
        directory_index.relocate(mover, row_id, second).unwrap();
        assert_eq!(
            directory_index.resolve(mover.snapshot, row_id).unwrap(),
            second
        );
        transactions.commit(mover).unwrap();
        assert_eq!(
            directory_index
                .resolve(old_reader.snapshot, row_id)
                .unwrap(),
            first
        );
        transactions.abort(old_reader).unwrap();

        let current = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            directory_index.resolve(current.snapshot, row_id).unwrap(),
            second
        );
        transactions.abort(current).unwrap();
    }

    #[test]
    fn root_grows_and_contracts_while_repacking_leaf_levels() {
        let directory = tempdir().unwrap();
        let wal = Arc::new(Mutex::new(
            Wal::create(
                directory.path().join("height.coh-wal"),
                uuid::Uuid::new_v4(),
                WalOptions::default(),
            )
            .unwrap(),
        ));
        let transactions = Arc::new(TransactionManager::new(wal).unwrap());
        let pool = Arc::new(BufferPool::new(MemoryStore::new(512), 64).unwrap());
        let tree = BPlusTree::create(pool, Arc::clone(&transactions)).unwrap();
        for number in 0..100_u8 {
            let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
            tree.insert(
                transaction,
                format!("k:{number:03}").as_bytes(),
                &[number; 100],
            )
            .unwrap();
            transactions.commit(transaction).unwrap();
        }
        let grown = tree.check_integrity().unwrap();
        assert!(grown.height >= 3);

        let deleter = transactions.begin(IsolationLevel::Snapshot).unwrap();
        for number in 0..95_u8 {
            tree.delete(deleter, format!("k:{number:03}").as_bytes(), &[number; 100])
                .unwrap();
        }
        transactions.commit(deleter).unwrap();
        let compactor = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(tree.compact(compactor).unwrap(), 95);
        transactions.commit(compactor).unwrap();
        let contracted = tree.check_integrity().unwrap();
        assert_eq!(contracted.height, 2);
        assert_eq!(contracted.leaf_pages, 2);
        assert_eq!(contracted.entries, 5);
    }

    #[test]
    fn randomized_mutations_match_an_ordered_reference_model() {
        let directory = tempdir().unwrap();
        let wal = Arc::new(Mutex::new(
            Wal::create(
                directory.path().join("random.coh-wal"),
                uuid::Uuid::new_v4(),
                WalOptions::default(),
            )
            .unwrap(),
        ));
        let transactions = Arc::new(TransactionManager::new(wal).unwrap());
        let pool = Arc::new(BufferPool::new(MemoryStore::new(512), 64).unwrap());
        let tree = BPlusTree::create(pool, Arc::clone(&transactions)).unwrap();
        let mut model = std::collections::BTreeSet::new();
        let mut state = 0x5eed_1234_u64;
        for step in 0..120 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let key = u8::try_from((state >> 32) % 20).unwrap();
            let value = u8::try_from((state >> 40) % 4).unwrap();
            let pair = (key, value);
            if state & 1 == 0 {
                if model.insert(pair) {
                    let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
                    tree.insert(transaction, &[key], &[value]).unwrap();
                    transactions.commit(transaction).unwrap();
                }
            } else if model.remove(&pair) {
                let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
                tree.delete(transaction, &[key], &[value]).unwrap();
                transactions.commit(transaction).unwrap();
            }

            if step % 20 == 0 {
                let compactor = transactions.begin(IsolationLevel::Snapshot).unwrap();
                tree.compact(compactor).unwrap();
                transactions.commit(compactor).unwrap();
                let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
                let actual: Vec<_> = tree
                    .range(reader.snapshot, None, None)
                    .unwrap()
                    .into_iter()
                    .map(|entry| (entry.key[0], entry.value[0]))
                    .collect();
                assert_eq!(actual, model.iter().copied().collect::<Vec<_>>());
                let reverse: Vec<_> = tree
                    .range_reverse(reader.snapshot, None, None)
                    .unwrap()
                    .into_iter()
                    .map(|entry| (entry.key[0], entry.value[0]))
                    .collect();
                assert_eq!(reverse, model.iter().rev().copied().collect::<Vec<_>>());
                transactions.abort(reader).unwrap();
                tree.check_integrity().unwrap();
            }
        }
    }
}
