//! Concurrent bounded buffer management for Coheryn physical pages.
//!
//! The manager separates short-lived metadata coordination from per-page
//! read/write latches. A pinned frame cannot be evicted. Dirty frames are
//! checksummed by the page encoder before reaching the [`PageStore`].

use coheryn_page::{
    page_payload, replace_page_payload, set_page_lsn, PageError, PageHeader, PageId, PageType,
};
use coheryn_storage::{AllocationSnapshot, PageStore, StorageError};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// A bounded cache of physical pages backed by a [`PageStore`].
pub struct BufferPool<S: PageStore> {
    store: Mutex<S>,
    frames: Mutex<HashMap<PageId, Arc<Frame>>>,
    capacity: usize,
    access_clock: AtomicU64,
}

impl<S: PageStore> BufferPool<S> {
    /// Creates an empty pool with room for `capacity` physical pages.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError::CapacityZero`] when no frame can be retained.
    pub fn new(store: S, capacity: usize) -> Result<Self, BufferError> {
        if capacity == 0 {
            return Err(BufferError::CapacityZero);
        }
        Ok(Self {
            store: Mutex::new(store),
            frames: Mutex::new(HashMap::with_capacity(capacity)),
            capacity,
            access_clock: AtomicU64::new(1),
        })
    }

    /// Pins a page, loading it and evicting an unpinned frame when necessary.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when synchronization is poisoned, storage
    /// cannot read/validate the page, or every frame is currently pinned.
    pub fn pin(&self, page_id: PageId) -> Result<PageGuard, BufferError> {
        let mut frames = self.lock_frames()?;
        if let Some(frame) = frames.get(&page_id) {
            frame.pin_count.fetch_add(1, Ordering::AcqRel);
            frame.touch(self.tick());
            return Ok(PageGuard {
                frame: Arc::clone(frame),
            });
        }

        self.make_capacity(&mut frames)?;
        let page = self.lock_store()?.read_page(page_id)?;
        let frame = Arc::new(Frame::new(page_id, page, self.tick()));
        frames.insert(page_id, Arc::clone(&frame));
        Ok(PageGuard { frame })
    }

    /// Allocates a durable page and returns it pinned in the pool.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when no frame can be evicted or storage cannot
    /// allocate, publish, and read the new page.
    pub fn allocate(&self, page_type: PageType) -> Result<PageGuard, BufferError> {
        let mut frames = self.lock_frames()?;
        self.make_capacity(&mut frames)?;
        let page_id = self.lock_store()?.allocate_page(page_type)?;
        let page = self.lock_store()?.read_page(page_id)?;
        let frame = Arc::new(Frame::new(page_id, page, self.tick()));
        frames.insert(page_id, Arc::clone(&frame));
        Ok(PageGuard { frame })
    }

    /// Durably releases one clean, unpinned page for physical reuse.
    ///
    /// The caller must first prove the page unreachable from every published
    /// catalog root. Resident dirty or pinned pages fail closed.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when the page is pinned, dirty, synchronization
    /// is poisoned, or the backing store rejects release publication.
    pub fn release(&self, page_id: PageId) -> Result<(), BufferError> {
        let mut frames = self.lock_frames()?;
        if let Some(frame) = frames.get(&page_id) {
            if frame.pin_count.load(Ordering::Acquire) != 0 {
                return Err(BufferError::PagePinned(page_id));
            }
            if frame.dirty.load(Ordering::Acquire) {
                return Err(BufferError::DirtyPageRelease(page_id));
            }
            frames.remove(&page_id);
        }
        self.lock_store()?.release_page(page_id)?;
        Ok(())
    }

    /// Copy-on-write publishes an opaque, checksummed catalog snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when the payload is too large or the backing
    /// store cannot durably rotate the catalog root.
    pub fn publish_catalog(&self, payload: &[u8]) -> Result<PageId, BufferError> {
        Ok(self.lock_store()?.publish_catalog(payload)?)
    }

    /// Rotates durable metadata to an already flushed catalog page graph.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when the root is invalid or the backing store
    /// cannot durably publish it.
    pub fn publish_catalog_root(&self, root: PageId) -> Result<(), BufferError> {
        self.lock_store()?.publish_catalog_root(root)?;
        Ok(())
    }

    /// Returns the backing store's durable allocation and root snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] for poisoned synchronization or corrupt metadata.
    pub fn allocation_snapshot(&self) -> Result<AllocationSnapshot, BufferError> {
        Ok(self.lock_store()?.allocation_snapshot()?)
    }

    /// Publishes a checkpoint LSN through the backing store's redundant roots.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when durable superblock publication fails.
    pub fn publish_checkpoint(&self, checkpoint_lsn: u64) -> Result<(), BufferError> {
        self.lock_store()?.publish_checkpoint(checkpoint_lsn)?;
        Ok(())
    }

    /// Flushes one cached dirty page without evicting it.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when the page is not cached, synchronization is
    /// poisoned, or the backing store rejects the write.
    pub fn flush_page(&self, page_id: PageId) -> Result<(), BufferError> {
        let frame = self
            .lock_frames()?
            .get(&page_id)
            .cloned()
            .ok_or(BufferError::PageNotCached(page_id))?;
        self.flush_frame(&frame)
    }

    /// Flushes every dirty frame and synchronizes the backing page store.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] on synchronization poisoning or the first
    /// failed page write/sync. A frame remains dirty when its write fails.
    pub fn flush_all(&self) -> Result<(), BufferError> {
        let frames: Vec<_> = self.lock_frames()?.values().cloned().collect();
        for frame in frames {
            self.flush_frame(&frame)?;
        }
        self.lock_store()?.sync_pages()?;
        Ok(())
    }

    /// Synchronizes page-store writes that were flushed individually.
    ///
    /// This supports copy-on-write structures that must make new unreachable
    /// pages durable before atomically publishing their root reference.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when synchronization is poisoned or storage
    /// cannot make prior writes durable.
    pub fn sync_store(&self) -> Result<(), BufferError> {
        self.lock_store()?.sync_pages()?;
        Ok(())
    }

    /// Flushes and synchronizes a selected set of pages.
    ///
    /// A requested page absent from the cache was already flushed as part of
    /// eviction and therefore needs no additional write.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] when a resident page cannot be written or the
    /// backing store cannot synchronize prior writes.
    pub fn flush_pages(&self, page_ids: &[PageId]) -> Result<(), BufferError> {
        for page_id in page_ids {
            let frame = self.lock_frames()?.get(page_id).cloned();
            if let Some(frame) = frame {
                self.flush_frame(&frame)?;
            }
        }
        self.sync_store()
    }

    /// Returns the number of resident frames.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] if frame-table synchronization is poisoned.
    pub fn resident_pages(&self) -> Result<usize, BufferError> {
        Ok(self.lock_frames()?.len())
    }

    /// Returns the backing store's fixed physical page size.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] if page-store synchronization is poisoned.
    pub fn page_size(&self) -> Result<usize, BufferError> {
        Ok(self.lock_store()?.page_size())
    }

    fn make_capacity(&self, frames: &mut HashMap<PageId, Arc<Frame>>) -> Result<(), BufferError> {
        if frames.len() < self.capacity {
            return Ok(());
        }
        let victim = frames
            .values()
            .filter(|frame| frame.pin_count.load(Ordering::Acquire) == 0)
            .min_by_key(|frame| frame.last_access.load(Ordering::Acquire))
            .cloned()
            .ok_or(BufferError::NoEvictableFrame)?;
        self.flush_frame(&victim)?;
        frames.remove(&victim.page_id);
        Ok(())
    }

    fn flush_frame(&self, frame: &Frame) -> Result<(), BufferError> {
        let page = frame
            .data
            .read()
            .map_err(|_| BufferError::Poisoned("page read latch"))?;
        if !frame.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        self.lock_store()?.write_page(frame.page_id, &page)?;
        frame.dirty.store(false, Ordering::Release);
        Ok(())
    }

    fn tick(&self) -> u64 {
        self.access_clock.fetch_add(1, Ordering::Relaxed)
    }

    fn lock_frames(&self) -> Result<MutexGuard<'_, HashMap<PageId, Arc<Frame>>>, BufferError> {
        self.frames
            .lock()
            .map_err(|_| BufferError::Poisoned("buffer frame table"))
    }

    fn lock_store(&self) -> Result<MutexGuard<'_, S>, BufferError> {
        self.store
            .lock()
            .map_err(|_| BufferError::Poisoned("page store"))
    }
}

struct Frame {
    page_id: PageId,
    data: RwLock<Vec<u8>>,
    pin_count: AtomicUsize,
    dirty: AtomicBool,
    last_access: AtomicU64,
}

impl Frame {
    fn new(page_id: PageId, page: Vec<u8>, access: u64) -> Self {
        Self {
            page_id,
            data: RwLock::new(page),
            pin_count: AtomicUsize::new(1),
            dirty: AtomicBool::new(false),
            last_access: AtomicU64::new(access),
        }
    }

    fn touch(&self, access: u64) {
        self.last_access.store(access, Ordering::Release);
    }
}

/// A pin preventing one resident frame from being evicted.
pub struct PageGuard {
    frame: Arc<Frame>,
}

impl PageGuard {
    /// Returns the pinned physical page ID.
    pub fn page_id(&self) -> PageId {
        self.frame.page_id
    }

    /// Acquires a shared latch for reading header and payload bytes.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] if a previous panic poisoned this page latch.
    pub fn read(&self) -> Result<PageReadGuard<'_>, BufferError> {
        Ok(PageReadGuard {
            data: self
                .frame
                .data
                .read()
                .map_err(|_| BufferError::Poisoned("page read latch"))?,
        })
    }

    /// Acquires an exclusive latch for replacing the page payload.
    ///
    /// # Errors
    ///
    /// Returns [`BufferError`] if a previous panic poisoned this page latch.
    pub fn write(&self) -> Result<PageWriteGuard<'_>, BufferError> {
        Ok(PageWriteGuard {
            data: self
                .frame
                .data
                .write()
                .map_err(|_| BufferError::Poisoned("page write latch"))?,
            dirty: &self.frame.dirty,
        })
    }

    /// Reports whether this frame has unflushed modifications.
    pub fn is_dirty(&self) -> bool {
        self.frame.dirty.load(Ordering::Acquire)
    }
}

impl Drop for PageGuard {
    fn drop(&mut self) {
        let previous = self.frame.pin_count.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0, "page pin count underflow");
    }
}

/// Shared-latch view of a pinned page.
pub struct PageReadGuard<'a> {
    data: RwLockReadGuard<'a, Vec<u8>>,
}

impl PageReadGuard<'_> {
    /// Decodes the current physical page header.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] if in-memory page bytes are malformed.
    pub fn header(&self) -> Result<PageHeader, PageError> {
        PageHeader::decode(&self.data)
    }

    /// Returns the meaningful page payload.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] if in-memory page bytes fail validation.
    pub fn payload(&self) -> Result<&[u8], PageError> {
        page_payload(&self.data)
    }
}

impl Deref for PageReadGuard<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

/// Exclusive-latch view used to perform checksummed page mutations.
pub struct PageWriteGuard<'a> {
    data: RwLockWriteGuard<'a, Vec<u8>>,
    dirty: &'a AtomicBool,
}

impl PageWriteGuard<'_> {
    /// Replaces the meaningful payload while preserving header identity.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] when the current page is malformed or the new
    /// payload exceeds the physical page capacity. Failed replacement does not
    /// mark the frame dirty.
    pub fn replace_payload(&mut self, payload: &[u8]) -> Result<(), PageError> {
        replace_page_payload(&mut self.data, payload)?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }

    /// Replaces the payload and records the WAL LSN responsible for the change.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] when the page or replacement payload is invalid.
    /// The dirty flag is set only after both checksummed mutations succeed.
    pub fn replace_payload_at_lsn(
        &mut self,
        payload: &[u8],
        page_lsn: u64,
    ) -> Result<(), PageError> {
        replace_page_payload(&mut self.data, payload)?;
        set_page_lsn(&mut self.data, page_lsn)?;
        self.dirty.store(true, Ordering::Release);
        Ok(())
    }
}

/// Buffer-management failure.
#[derive(Debug)]
pub enum BufferError {
    /// Pool capacity must include at least one frame.
    CapacityZero,
    /// All resident frames are pinned and therefore ineligible for eviction.
    NoEvictableFrame,
    /// Requested flush target is not resident.
    PageNotCached(PageId),
    /// A pinned frame cannot be physically released.
    PagePinned(PageId),
    /// A dirty frame must be durably flushed and revalidated before release.
    DirtyPageRelease(PageId),
    /// A prior panic poisoned a synchronization primitive.
    Poisoned(&'static str),
    /// Backing page-store failure.
    Storage(StorageError),
}

impl fmt::Display for BufferError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityZero => write!(formatter, "buffer pool capacity must be non-zero"),
            Self::NoEvictableFrame => write!(formatter, "all buffer frames are pinned"),
            Self::PageNotCached(page_id) => write!(formatter, "page {} is not cached", page_id.0),
            Self::PagePinned(page_id) => write!(formatter, "page {} is pinned", page_id.0),
            Self::DirtyPageRelease(page_id) => {
                write!(formatter, "dirty page {} cannot be released", page_id.0)
            }
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
            Self::Storage(source) => source.fmt(formatter),
        }
    }
}

impl Error for BufferError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage(source) => Some(source),
            _ => None,
        }
    }
}

impl From<StorageError> for BufferError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_storage::{CreateOptions, DatabaseFile};
    use std::io;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn dirty_payload_survives_flush_and_reopen() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("buffer.coh");
        let store = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
        let pool = BufferPool::new(store, 2).unwrap();
        let page_id = {
            let page = pool.allocate(PageType::Heap).unwrap();
            page.write()
                .unwrap()
                .replace_payload(b"durable row")
                .unwrap();
            let page_id = page.page_id();
            pool.flush_all().unwrap();
            page_id
        };
        drop(pool);

        let mut reopened = DatabaseFile::open(path).unwrap();
        let bytes = reopened.read_page(page_id).unwrap();
        assert_eq!(page_payload(&bytes).unwrap(), b"durable row");
    }

    #[test]
    fn eviction_flushes_least_recently_used_unpinned_frame() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("evict.coh");
        let store = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = BufferPool::new(store, 1).unwrap();
        let first_id = {
            let first = pool.allocate(PageType::Heap).unwrap();
            first.write().unwrap().replace_payload(b"first").unwrap();
            first.page_id()
        };
        let second = pool.allocate(PageType::Heap).unwrap();
        assert_ne!(first_id, second.page_id());
        assert_eq!(pool.resident_pages().unwrap(), 1);
        drop(second);
        let first = pool.pin(first_id).unwrap();
        assert_eq!(first.read().unwrap().payload().unwrap(), b"first");
    }

    #[test]
    fn refuses_to_evict_a_pinned_frame() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("pinned.coh");
        let store = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = BufferPool::new(store, 1).unwrap();
        let pinned = pool.allocate(PageType::Heap).unwrap();
        assert!(matches!(
            pool.allocate(PageType::Heap),
            Err(BufferError::NoEvictableFrame)
        ));
        drop(pinned);
        assert!(pool.allocate(PageType::Heap).is_ok());
    }

    #[test]
    fn concurrent_readers_share_one_resident_frame() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("readers.coh");
        let mut store = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let page_id = store.allocate_page(PageType::Catalog).unwrap();
        let pool = Arc::new(BufferPool::new(store, 2).unwrap());
        let mut threads = Vec::new();
        for _ in 0..8 {
            let pool = Arc::clone(&pool);
            threads.push(thread::spawn(move || {
                for _ in 0..100 {
                    let page = pool.pin(page_id).unwrap();
                    assert_eq!(page.read().unwrap().header().unwrap().page_id, page_id);
                }
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(pool.resident_pages().unwrap(), 1);
    }

    struct FailingStore {
        inner: DatabaseFile,
        fail_writes: Arc<AtomicBool>,
    }

    impl PageStore for FailingStore {
        fn page_size(&self) -> usize {
            self.inner.page_size()
        }

        fn page_count(&self) -> u64 {
            self.inner.page_count()
        }

        fn read_page(&mut self, page_id: PageId) -> Result<Vec<u8>, StorageError> {
            self.inner.read_page(page_id)
        }

        fn write_page(&mut self, page_id: PageId, page: &[u8]) -> Result<(), StorageError> {
            if self.fail_writes.load(Ordering::Acquire) {
                return Err(StorageError::FileIo(io::Error::new(
                    io::ErrorKind::Other,
                    "injected page-write failure",
                )));
            }
            self.inner.write_page(page_id, page)
        }

        fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
            self.inner.allocate_page(page_type)
        }

        fn sync_pages(&mut self) -> Result<(), StorageError> {
            self.inner.sync_pages()
        }
    }

    #[test]
    fn failed_flush_preserves_dirty_state_for_retry() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("fault.coh");
        let fail_writes = Arc::new(AtomicBool::new(false));
        let store = FailingStore {
            inner: DatabaseFile::create(path, CreateOptions::default()).unwrap(),
            fail_writes: Arc::clone(&fail_writes),
        };
        let pool = BufferPool::new(store, 1).unwrap();
        let page = pool.allocate(PageType::Heap).unwrap();
        page.write().unwrap().replace_payload(b"retry me").unwrap();

        fail_writes.store(true, Ordering::Release);
        assert!(matches!(pool.flush_all(), Err(BufferError::Storage(_))));
        assert!(page.is_dirty());

        fail_writes.store(false, Ordering::Release);
        pool.flush_all().unwrap();
        assert!(!page.is_dirty());
    }

    #[test]
    fn release_rejects_pins_and_dirt_then_reuses_a_clean_page() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("release.coh");
        let store = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = BufferPool::new(store, 4).unwrap();
        let page = pool.allocate(PageType::Heap).unwrap();
        let page_id = page.page_id();
        page.write().unwrap().replace_payload(b"retired").unwrap();
        assert!(matches!(
            pool.release(page_id),
            Err(BufferError::PagePinned(id)) if id == page_id
        ));
        drop(page);
        assert!(matches!(
            pool.release(page_id),
            Err(BufferError::DirtyPageRelease(id)) if id == page_id
        ));
        pool.flush_page(page_id).unwrap();
        pool.release(page_id).unwrap();
        let reused = pool.allocate(PageType::Catalog).unwrap();
        assert_eq!(reused.page_id(), page_id);
        assert_eq!(
            reused.read().unwrap().header().unwrap().page_type,
            PageType::Catalog
        );
        assert!(reused.read().unwrap().payload().unwrap().is_empty());
    }
}
