//! Checksummed immutable HNSW graph persistence.
//!
//! Graphs are rebuildable derived state. Nodes contain only authoritative,
//! generation-qualified vector references; vector payloads remain in
//! `coheryn-vector` segments.

use coheryn_buffer::{BufferError, BufferPool};
use coheryn_page::{PageError, PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use coheryn_vector::{
    DistanceMetric, NormalizationPolicy, VectorElementType, VectorId, VectorReference,
    VectorSearchError, VectorSpaceId, VectorType,
};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;

mod algorithm;

pub use algorithm::{build_graph, search_graph, HnswSearchReport, MAX_SEARCH_EF};

const GRAPH_MAGIC: u32 = u32::from_le_bytes(*b"COHG");
const GRAPH_VERSION: u16 = 1;
const GRAPH_HEADER_SIZE: usize = 192;
const GRAPH_HEADER_SIZE_U16: u16 = 192;
const GRAPH_CHECKSUM_OFFSET: usize = 12;
const GRAPH_CHECKSUM_END: usize = 16;
const NODE_HEADER_SIZE: usize = 32;
const REFERENCE_SIZE: usize = 24;
const CHAIN_MAGIC: u32 = u32::from_le_bytes(*b"COHP");
const CHAIN_VERSION: u16 = 1;
const CHAIN_HEADER_SIZE: usize = 80;
const CHAIN_FIRST: u16 = 1;
const CHAIN_LAST: u16 = 2;

/// Maximum persistent graph image size in format 0.1.
pub const MAX_GRAPH_BYTES: usize = 256 * 1024 * 1024;
/// Maximum nodes accepted in one graph image.
pub const MAX_GRAPH_NODES: usize = 65_536;
/// Maximum node level accepted in format 0.1.
pub const MAX_GRAPH_LEVEL: u16 = 32;
/// Maximum configured base neighbor count.
pub const MAX_M: u16 = 128;

/// Construction parameters persisted with one graph generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HnswParameters {
    /// Maximum base neighbor count.
    pub m: u16,
    /// Construction candidate breadth.
    pub ef_construction: u32,
}

impl HnswParameters {
    /// Creates bounded construction parameters.
    ///
    /// # Errors
    ///
    /// Rejects `m` outside `2..=128` or construction breadth below `m` or
    /// above 1,048,576.
    pub fn new(m: u16, ef_construction: u32) -> Result<Self, HnswError> {
        if !(2..=MAX_M).contains(&m)
            || ef_construction < u32::from(m)
            || ef_construction > 1_048_576
        {
            return Err(HnswError::InvalidParameters);
        }
        Ok(Self { m, ef_construction })
    }
}

/// Immutable source and build metadata supplied to graph construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HnswBuildMetadata {
    /// Stable catalog index object identity.
    pub index_id: u64,
    /// Authoritative vector segment identity.
    pub segment_id: u64,
    /// Exact source segment root observed by the builder.
    pub source_root: PageId,
    /// Complete semantic vector type.
    pub vector_type: VectorType,
    /// Construction limits.
    pub parameters: HnswParameters,
    /// Nonzero build generation.
    pub build_generation: u64,
    /// Greatest incorporated commit sequence.
    pub applied_commit_sequence: u64,
}

/// One graph node with neighbor lists from level zero upward.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HnswNode {
    /// Authoritative generation-qualified vector identity.
    pub reference: VectorReference,
    /// Strictly ordered neighbors for each level, beginning with level zero.
    pub neighbors: Vec<Vec<VectorReference>>,
}

/// One immutable graph generation bound to an exact source segment root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HnswGraph {
    /// Stable catalog index object identity.
    pub index_id: u64,
    /// Authoritative vector segment identity.
    pub segment_id: u64,
    /// Exact vector segment root observed during construction.
    pub source_root: PageId,
    /// Complete semantic vector type.
    pub vector_type: VectorType,
    /// Construction limits.
    pub parameters: HnswParameters,
    /// Nonzero immutable build generation.
    pub build_generation: u64,
    /// Greatest incorporated commit sequence; zero for whole-segment builds.
    pub applied_commit_sequence: u64,
    /// Traversal entry point.
    pub entry_point: VectorReference,
    /// Nodes in strict reference order.
    pub nodes: Vec<HnswNode>,
}

impl HnswGraph {
    /// Builds a deterministic connected level-zero persistence foundation.
    ///
    /// This topology establishes durable graph and lifecycle semantics. The
    /// later construction milestone replaces it with multilayer neighbor
    /// selection without changing the format.
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] for invalid identities, parameters, source
    /// references, duplicate input, or format bounds.
    pub fn level_zero_chain(
        metadata: HnswBuildMetadata,
        references: &[VectorReference],
    ) -> Result<Self, HnswError> {
        let mut references = references.to_vec();
        references.sort_unstable();
        if references.is_empty() || references.len() > MAX_GRAPH_NODES {
            return Err(HnswError::InvalidNodeCount);
        }
        if references.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(HnswError::InvalidTopology);
        }
        let nodes = references
            .iter()
            .enumerate()
            .map(|(index, reference)| {
                let mut neighbors = Vec::with_capacity(2);
                if let Some(previous) = index.checked_sub(1).and_then(|value| references.get(value))
                {
                    neighbors.push(*previous);
                }
                if let Some(next) = references.get(index + 1) {
                    neighbors.push(*next);
                }
                HnswNode {
                    reference: *reference,
                    neighbors: vec![neighbors],
                }
            })
            .collect();
        let graph = Self {
            index_id: metadata.index_id,
            segment_id: metadata.segment_id,
            source_root: metadata.source_root,
            vector_type: metadata.vector_type,
            parameters: metadata.parameters,
            build_generation: metadata.build_generation,
            applied_commit_sequence: metadata.applied_commit_sequence,
            entry_point: references[0],
            nodes,
        };
        graph.validate()?;
        Ok(graph)
    }

    /// Validates identities, bounds, node order, targets, degrees, symmetry,
    /// and level-zero connectivity.
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] on the first invalid graph invariant.
    pub fn validate(&self) -> Result<(), HnswError> {
        if self.index_id == 0
            || self.segment_id == 0
            || self.source_root.0 == 0
            || self.build_generation == 0
        {
            return Err(HnswError::InvalidIdentity);
        }
        HnswParameters::new(self.parameters.m, self.parameters.ef_construction)?;
        if self.nodes.is_empty() || self.nodes.len() > MAX_GRAPH_NODES {
            return Err(HnswError::InvalidNodeCount);
        }
        let mut node_levels = HashMap::with_capacity(self.nodes.len());
        let mut prior = None;
        for node in &self.nodes {
            if node.reference.segment_id() != self.segment_id
                || prior.is_some_and(|prior| prior >= node.reference)
                || node.neighbors.is_empty()
                || node.neighbors.len() > usize::from(MAX_GRAPH_LEVEL) + 1
            {
                return Err(HnswError::InvalidTopology);
            }
            prior = Some(node.reference);
            node_levels.insert(node.reference, node.neighbors.len() - 1);
        }
        let entry_level = node_levels
            .get(&self.entry_point)
            .copied()
            .ok_or(HnswError::InvalidEntryPoint)?;
        let maximum_level = node_levels.values().copied().max().unwrap_or(0);
        if entry_level != maximum_level {
            return Err(HnswError::InvalidEntryPoint);
        }
        for node in &self.nodes {
            for (level, neighbors) in node.neighbors.iter().enumerate() {
                let limit = if level == 0 {
                    usize::from(self.parameters.m) * 2
                } else {
                    usize::from(self.parameters.m)
                };
                if neighbors.len() > limit
                    || neighbors.windows(2).any(|pair| pair[0] >= pair[1])
                    || neighbors.iter().any(|neighbor| {
                        *neighbor == node.reference
                            || node_levels
                                .get(neighbor)
                                .map_or(true, |target_level| *target_level < level)
                    })
                {
                    return Err(HnswError::InvalidTopology);
                }
            }
        }
        for node in &self.nodes {
            for neighbor in &node.neighbors[0] {
                let target = self
                    .nodes
                    .binary_search_by_key(neighbor, |node| node.reference)
                    .ok()
                    .and_then(|index| self.nodes.get(index))
                    .ok_or(HnswError::InvalidTopology)?;
                if target.neighbors[0].binary_search(&node.reference).is_err() {
                    return Err(HnswError::InvalidTopology);
                }
            }
        }
        let mut reached = HashSet::new();
        let mut pending = vec![self.entry_point];
        while let Some(reference) = pending.pop() {
            if !reached.insert(reference) {
                continue;
            }
            let index = self
                .nodes
                .binary_search_by_key(&reference, |node| node.reference)
                .map_err(|_| HnswError::InvalidTopology)?;
            pending.extend(self.nodes[index].neighbors[0].iter().copied());
        }
        if reached.len() != self.nodes.len() {
            return Err(HnswError::DisconnectedGraph);
        }
        Ok(())
    }
}

/// Durable graph-chain publication result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedHnswGraph {
    /// First immutable graph page.
    pub root: PageId,
    /// Ordered complete page ownership set.
    pub pages: Vec<PageId>,
    /// Stable graph index identity.
    pub index_id: u64,
    /// Published build generation.
    pub build_generation: u64,
}

/// Encodes, writes, and synchronizes one immutable graph page chain.
///
/// # Errors
///
/// Returns [`HnswError`] for graph validation, encoding, allocation, page, or
/// synchronization failure.
pub fn publish_graph<S: PageStore>(
    pool: &BufferPool<S>,
    graph: &HnswGraph,
) -> Result<PublishedHnswGraph, HnswError> {
    let encoded = encode_graph(graph)?;
    let page_size = pool.page_size()?;
    let chunk_capacity = page_size
        .checked_sub(PAGE_HEADER_SIZE + CHAIN_HEADER_SIZE)
        .filter(|capacity| *capacity > 0)
        .ok_or(HnswError::PageTooSmall(page_size))?;
    let page_count = encoded.len().div_ceil(chunk_capacity);
    let mut pages = Vec::with_capacity(page_count);
    for _ in 0..page_count {
        pages.push(pool.allocate(PageType::HnswGraph)?.page_id());
    }
    for (index, page_id) in pages.iter().copied().enumerate() {
        let offset = index
            .checked_mul(chunk_capacity)
            .ok_or(HnswError::GraphTooLarge)?;
        let end = offset.saturating_add(chunk_capacity).min(encoded.len());
        let next = pages.get(index + 1).copied().unwrap_or(PageId(0));
        let mut flags = 0;
        if index == 0 {
            flags |= CHAIN_FIRST;
        }
        if next.0 == 0 {
            flags |= CHAIN_LAST;
        }
        let payload = encode_chain_page(
            graph.index_id,
            u64::try_from(offset).map_err(|_| HnswError::GraphTooLarge)?,
            next,
            flags,
            &encoded[offset..end],
        )?;
        pool.pin(page_id)?.write()?.replace_payload(&payload)?;
    }
    pool.flush_pages(&pages)?;
    Ok(PublishedHnswGraph {
        root: pages[0],
        pages,
        index_id: graph.index_id,
        build_generation: graph.build_generation,
    })
}

/// Reopens and fully validates one immutable graph page chain.
///
/// # Errors
///
/// Rejects malformed topology, checksums, page types, cycles, discontinuous
/// chunks, inconsistent identities, and format bounds.
pub fn open_graph<S: PageStore>(
    pool: &BufferPool<S>,
    root: PageId,
) -> Result<(HnswGraph, Vec<PageId>), HnswError> {
    if root.0 == 0 {
        return Err(HnswError::InvalidRoot);
    }
    let mut current = root;
    let mut expected_index = None;
    let mut pages = Vec::new();
    let mut seen = HashSet::new();
    let mut encoded = Vec::new();
    loop {
        if !seen.insert(current) {
            return Err(HnswError::Cycle(current));
        }
        let page = pool.pin(current)?;
        let read = page.read()?;
        if read.header()?.page_type != PageType::HnswGraph {
            return Err(HnswError::WrongPageType(current));
        }
        let payload = read.payload()?;
        if payload.len() < CHAIN_HEADER_SIZE {
            return Err(HnswError::InvalidChain);
        }
        let flags = read_u16(payload, 6);
        let index_id = read_u64(payload, 8);
        let offset = read_u64(payload, 16);
        let next = PageId(read_u64(payload, 24));
        let chunk_length =
            usize::try_from(read_u32(payload, 32)).map_err(|_| HnswError::GraphTooLarge)?;
        if read_u32(payload, 0) != CHAIN_MAGIC
            || read_u16(payload, 4) != CHAIN_VERSION
            || payload[36..CHAIN_HEADER_SIZE].iter().any(|byte| *byte != 0)
            || offset != encoded.len() as u64
            || (pages.is_empty() != (flags & CHAIN_FIRST != 0))
            || flags & !(CHAIN_FIRST | CHAIN_LAST) != 0
            || ((next.0 == 0) != (flags & CHAIN_LAST != 0))
            || expected_index.is_some_and(|expected| expected != index_id)
        {
            return Err(HnswError::InvalidChain);
        }
        expected_index = Some(index_id);
        let end = CHAIN_HEADER_SIZE
            .checked_add(chunk_length)
            .filter(|end| *end == payload.len())
            .ok_or(HnswError::InvalidChain)?;
        encoded
            .len()
            .checked_add(chunk_length)
            .filter(|length| *length <= MAX_GRAPH_BYTES)
            .ok_or(HnswError::GraphTooLarge)?;
        encoded.extend_from_slice(&payload[CHAIN_HEADER_SIZE..end]);
        pages.push(current);
        if next.0 == 0 {
            break;
        }
        current = next;
    }
    let graph = decode_graph(&encoded)?;
    if Some(graph.index_id) != expected_index {
        return Err(HnswError::IdentityMismatch);
    }
    Ok((graph, pages))
}

fn encode_graph(graph: &HnswGraph) -> Result<Vec<u8>, HnswError> {
    graph.validate()?;
    let mut output = vec![0; GRAPH_HEADER_SIZE];
    for node in &graph.nodes {
        encode_node(&mut output, node)?;
        if output.len() > MAX_GRAPH_BYTES {
            return Err(HnswError::GraphTooLarge);
        }
    }
    let maximum_level = graph
        .nodes
        .iter()
        .map(|node| node.neighbors.len() - 1)
        .max()
        .unwrap_or(0);
    put_u32(&mut output, 0, GRAPH_MAGIC);
    put_u16(&mut output, 4, GRAPH_VERSION);
    put_u16(&mut output, 6, GRAPH_HEADER_SIZE_U16);
    let total_length = u32::try_from(output.len()).map_err(|_| HnswError::GraphTooLarge)?;
    put_u32(&mut output, 8, total_length);
    put_u64(&mut output, 16, graph.index_id);
    put_u64(&mut output, 24, graph.segment_id);
    put_u64(&mut output, 32, graph.source_root.0);
    put_u32(&mut output, 40, graph.vector_type.dimensions());
    output[44] = graph.vector_type.element_type() as u8;
    output[45] = graph.vector_type.metric() as u8;
    output[46] = graph.vector_type.normalization() as u8;
    put_u16(&mut output, 48, graph.parameters.m);
    put_u16(
        &mut output,
        50,
        u16::try_from(maximum_level).map_err(|_| HnswError::InvalidTopology)?,
    );
    put_u32(&mut output, 52, graph.parameters.ef_construction);
    put_u32(
        &mut output,
        56,
        u32::try_from(graph.nodes.len()).map_err(|_| HnswError::InvalidNodeCount)?,
    );
    put_u64(&mut output, 64, graph.build_generation);
    put_u64(&mut output, 72, graph.applied_commit_sequence);
    put_reference(&mut output, 80, graph.entry_point);
    output[104..136].copy_from_slice(&graph.vector_type.space_id().bytes());
    let checksum = graph_checksum(&output);
    put_u32(&mut output, GRAPH_CHECKSUM_OFFSET, checksum);
    Ok(output)
}

fn decode_graph(bytes: &[u8]) -> Result<HnswGraph, HnswError> {
    if bytes.len() < GRAPH_HEADER_SIZE
        || read_u32(bytes, 0) != GRAPH_MAGIC
        || read_u16(bytes, 4) != GRAPH_VERSION
        || usize::from(read_u16(bytes, 6)) != GRAPH_HEADER_SIZE
        || usize::try_from(read_u32(bytes, 8)).ok() != Some(bytes.len())
        || read_u32(bytes, GRAPH_CHECKSUM_OFFSET) != graph_checksum(bytes)
        || bytes[47] != 0
        || bytes[60..64].iter().any(|byte| *byte != 0)
        || bytes[136..GRAPH_HEADER_SIZE].iter().any(|byte| *byte != 0)
    {
        return Err(HnswError::InvalidHeader);
    }
    let node_count =
        usize::try_from(read_u32(bytes, 56)).map_err(|_| HnswError::InvalidNodeCount)?;
    if node_count == 0 || node_count > MAX_GRAPH_NODES {
        return Err(HnswError::InvalidNodeCount);
    }
    let element_type = match bytes[44] {
        1 => VectorElementType::F32,
        2 => VectorElementType::F16,
        3 => VectorElementType::I8,
        _ => return Err(HnswError::InvalidVectorType),
    };
    let metric = match bytes[45] {
        1 => DistanceMetric::Cosine,
        2 => DistanceMetric::NegativeDotProduct,
        3 => DistanceMetric::SquaredEuclidean,
        _ => return Err(HnswError::InvalidVectorType),
    };
    let normalization = match bytes[46] {
        1 => NormalizationPolicy::Unrestricted,
        2 => NormalizationPolicy::RequiredUnit,
        _ => return Err(HnswError::InvalidVectorType),
    };
    let space_id = VectorSpaceId::new(
        bytes[104..136]
            .try_into()
            .map_err(|_| HnswError::InvalidVectorType)?,
    )
    .ok_or(HnswError::InvalidVectorType)?;
    let vector_type = VectorType::new(
        element_type,
        read_u32(bytes, 40),
        metric,
        normalization,
        space_id,
    )
    .map_err(|_| HnswError::InvalidVectorType)?;
    let mut nodes = Vec::with_capacity(node_count);
    let mut offset = GRAPH_HEADER_SIZE;
    for _ in 0..node_count {
        let (node, length) = decode_node(bytes.get(offset..).ok_or(HnswError::InvalidNode)?)?;
        offset = offset.checked_add(length).ok_or(HnswError::GraphTooLarge)?;
        nodes.push(node);
    }
    if offset != bytes.len() {
        return Err(HnswError::InvalidNode);
    }
    let graph = HnswGraph {
        index_id: read_u64(bytes, 16),
        segment_id: read_u64(bytes, 24),
        source_root: PageId(read_u64(bytes, 32)),
        vector_type,
        parameters: HnswParameters::new(read_u16(bytes, 48), read_u32(bytes, 52))?,
        build_generation: read_u64(bytes, 64),
        applied_commit_sequence: read_u64(bytes, 72),
        entry_point: read_reference(bytes, 80)?,
        nodes,
    };
    let encoded_maximum = usize::from(read_u16(bytes, 50));
    let actual_maximum = graph
        .nodes
        .iter()
        .map(|node| node.neighbors.len() - 1)
        .max()
        .unwrap_or(0);
    if encoded_maximum != actual_maximum {
        return Err(HnswError::InvalidTopology);
    }
    graph.validate()?;
    Ok(graph)
}

fn encode_node(output: &mut Vec<u8>, node: &HnswNode) -> Result<(), HnswError> {
    let start = output.len();
    let level_count = node.neighbors.len();
    let table_bytes = (level_count + 1)
        .checked_mul(4)
        .ok_or(HnswError::GraphTooLarge)?;
    output.resize(
        start
            .checked_add(NODE_HEADER_SIZE + table_bytes)
            .ok_or(HnswError::GraphTooLarge)?,
        0,
    );
    put_reference(output, start, node.reference);
    for (level, neighbors) in node.neighbors.iter().enumerate() {
        let level_offset =
            u32::try_from(output.len() - start).map_err(|_| HnswError::GraphTooLarge)?;
        put_u32(output, start + NODE_HEADER_SIZE + level * 4, level_offset);
        for neighbor in neighbors {
            let reference_start = output.len();
            output.resize(reference_start + REFERENCE_SIZE, 0);
            put_reference(output, reference_start, *neighbor);
        }
    }
    let total_length = u32::try_from(output.len() - start).map_err(|_| HnswError::GraphTooLarge)?;
    put_u32(
        output,
        start + NODE_HEADER_SIZE + level_count * 4,
        total_length,
    );
    put_u32(output, start + 24, total_length);
    put_u16(
        output,
        start + 28,
        u16::try_from(level_count - 1).map_err(|_| HnswError::InvalidTopology)?,
    );
    put_u16(
        output,
        start + 30,
        u16::try_from(level_count).map_err(|_| HnswError::InvalidTopology)?,
    );
    Ok(())
}

fn decode_node(bytes: &[u8]) -> Result<(HnswNode, usize), HnswError> {
    if bytes.len() < NODE_HEADER_SIZE {
        return Err(HnswError::InvalidNode);
    }
    let total_length = usize::try_from(read_u32(bytes, 24)).map_err(|_| HnswError::InvalidNode)?;
    let maximum_level = usize::from(read_u16(bytes, 28));
    let level_count = usize::from(read_u16(bytes, 30));
    if level_count != maximum_level + 1 || maximum_level > usize::from(MAX_GRAPH_LEVEL) {
        return Err(HnswError::InvalidNode);
    }
    let table_end = NODE_HEADER_SIZE
        .checked_add(
            (level_count + 1)
                .checked_mul(4)
                .ok_or(HnswError::InvalidNode)?,
        )
        .ok_or(HnswError::InvalidNode)?;
    if total_length > bytes.len()
        || total_length < table_end
        || usize::try_from(read_u32(bytes, NODE_HEADER_SIZE)).ok() != Some(table_end)
        || usize::try_from(read_u32(bytes, NODE_HEADER_SIZE + level_count * 4)).ok()
            != Some(total_length)
    {
        return Err(HnswError::InvalidNode);
    }
    let mut neighbors = Vec::with_capacity(level_count);
    for level in 0..level_count {
        let start = usize::try_from(read_u32(bytes, NODE_HEADER_SIZE + level * 4))
            .map_err(|_| HnswError::InvalidNode)?;
        let end = usize::try_from(read_u32(bytes, NODE_HEADER_SIZE + (level + 1) * 4))
            .map_err(|_| HnswError::InvalidNode)?;
        if start > end || end > total_length || (end - start) % REFERENCE_SIZE != 0 {
            return Err(HnswError::InvalidNode);
        }
        let mut level_neighbors = Vec::with_capacity((end - start) / REFERENCE_SIZE);
        for offset in (start..end).step_by(REFERENCE_SIZE) {
            level_neighbors.push(read_reference(bytes, offset)?);
        }
        neighbors.push(level_neighbors);
    }
    Ok((
        HnswNode {
            reference: read_reference(bytes, 0)?,
            neighbors,
        },
        total_length,
    ))
}

fn encode_chain_page(
    index_id: u64,
    offset: u64,
    next: PageId,
    flags: u16,
    chunk: &[u8],
) -> Result<Vec<u8>, HnswError> {
    let mut output = vec![0; CHAIN_HEADER_SIZE];
    put_u32(&mut output, 0, CHAIN_MAGIC);
    put_u16(&mut output, 4, CHAIN_VERSION);
    put_u16(&mut output, 6, flags);
    put_u64(&mut output, 8, index_id);
    put_u64(&mut output, 16, offset);
    put_u64(&mut output, 24, next.0);
    put_u32(
        &mut output,
        32,
        u32::try_from(chunk.len()).map_err(|_| HnswError::GraphTooLarge)?,
    );
    output.extend_from_slice(chunk);
    Ok(output)
}

fn graph_checksum(bytes: &[u8]) -> u32 {
    if bytes.len() < GRAPH_CHECKSUM_END {
        return crc32c::crc32c(bytes);
    }
    let checksum = crc32c::crc32c(&bytes[..GRAPH_CHECKSUM_OFFSET]);
    let checksum = crc32c::crc32c_append(checksum, &[0; 4]);
    crc32c::crc32c_append(checksum, &bytes[GRAPH_CHECKSUM_END..])
}

fn put_reference(bytes: &mut [u8], offset: usize, reference: VectorReference) {
    put_u64(bytes, offset, reference.segment_id());
    put_u64(bytes, offset + 8, reference.vector_id().get());
    put_u64(bytes, offset + 16, reference.generation());
}

fn read_reference(bytes: &[u8], offset: usize) -> Result<VectorReference, HnswError> {
    let vector_id = VectorId::new(read_u64(bytes, offset + 8)).ok_or(HnswError::InvalidIdentity)?;
    VectorReference::new(
        read_u64(bytes, offset),
        vector_id,
        read_u64(bytes, offset + 16),
    )
    .ok_or(HnswError::InvalidIdentity)
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

/// HNSW graph format, topology, or persistence failure.
#[derive(Debug)]
pub enum HnswError {
    /// Buffer/storage access failed.
    Buffer(BufferError),
    /// Physical page access or mutation failed.
    Page(PageError),
    /// Identity or reference zero is reserved.
    InvalidIdentity,
    /// Construction parameters exceed format bounds.
    InvalidParameters,
    /// Query breadth or requested result count is invalid.
    InvalidSearchParameters,
    /// Authoritative records disagree with graph identity, type, or nodes.
    SourceMismatch,
    /// Shared exact metric evaluation failed.
    Search(VectorSearchError),
    /// Node count is zero or exceeds format bounds.
    InvalidNodeCount,
    /// Node ordering, targets, levels, degrees, or symmetry are invalid.
    InvalidTopology,
    /// Level-zero graph does not connect every node.
    DisconnectedGraph,
    /// Entry point is absent or is not at the maximum graph level.
    InvalidEntryPoint,
    /// Encoded vector type is invalid.
    InvalidVectorType,
    /// Graph header, checksum, reserved bytes, or lengths are invalid.
    InvalidHeader,
    /// Encoded node header, offsets, or lengths are invalid.
    InvalidNode,
    /// Root page zero is reserved.
    InvalidRoot,
    /// A graph chain page has the wrong type.
    WrongPageType(PageId),
    /// A graph chain contains a page cycle.
    Cycle(PageId),
    /// Chain flags, offsets, links, identity, or chunk length are invalid.
    InvalidChain,
    /// Chain and graph identities disagree.
    IdentityMismatch,
    /// Page cannot hold the graph chain envelope.
    PageTooSmall(usize),
    /// Graph image exceeds format bounds.
    GraphTooLarge,
}

impl fmt::Display for HnswError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::InvalidIdentity => write!(formatter, "invalid HNSW identity"),
            Self::InvalidParameters => write!(formatter, "invalid HNSW parameters"),
            Self::InvalidSearchParameters => write!(formatter, "invalid HNSW search parameters"),
            Self::SourceMismatch => {
                write!(formatter, "HNSW graph disagrees with its source records")
            }
            Self::Search(source) => source.fmt(formatter),
            Self::InvalidNodeCount => write!(formatter, "invalid HNSW node count"),
            Self::InvalidTopology => write!(formatter, "invalid HNSW topology"),
            Self::DisconnectedGraph => write!(formatter, "disconnected HNSW level-zero graph"),
            Self::InvalidEntryPoint => write!(formatter, "invalid HNSW entry point"),
            Self::InvalidVectorType => write!(formatter, "invalid HNSW vector type"),
            Self::InvalidHeader => write!(formatter, "invalid HNSW graph header"),
            Self::InvalidNode => write!(formatter, "invalid HNSW node encoding"),
            Self::InvalidRoot => write!(formatter, "HNSW root zero is reserved"),
            Self::WrongPageType(page) => write!(formatter, "page {} is not an HNSW graph", page.0),
            Self::Cycle(page) => write!(formatter, "HNSW graph cycles at page {}", page.0),
            Self::InvalidChain => write!(formatter, "invalid HNSW graph page chain"),
            Self::IdentityMismatch => write!(formatter, "HNSW graph identity mismatch"),
            Self::PageTooSmall(size) => write!(formatter, "page size {size} cannot hold HNSW data"),
            Self::GraphTooLarge => write!(formatter, "HNSW graph exceeds format bounds"),
        }
    }
}

impl Error for HnswError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Page(source) => Some(source),
            Self::Search(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for HnswError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}

impl From<PageError> for HnswError {
    fn from(value: PageError) -> Self {
        Self::Page(value)
    }
}

impl From<VectorSearchError> for HnswError {
    fn from(value: VectorSearchError) -> Self {
        Self::Search(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_storage::{CreateOptions, DatabaseFile};

    fn graph(count: u64) -> HnswGraph {
        let vector_type = VectorType::new(
            VectorElementType::F32,
            2,
            DistanceMetric::SquaredEuclidean,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([4; 32]).unwrap(),
        )
        .unwrap();
        let references: Vec<_> = (1..=count)
            .map(|id| VectorReference::new(7, VectorId::new(id).unwrap(), 1).unwrap())
            .collect();
        HnswGraph::level_zero_chain(
            HnswBuildMetadata {
                index_id: 9,
                segment_id: 7,
                source_root: PageId(20),
                vector_type,
                parameters: HnswParameters::new(8, 64).unwrap(),
                build_generation: 1,
                applied_commit_sequence: 0,
            },
            &references,
        )
        .unwrap()
    }

    #[test]
    fn graph_codec_round_trips_and_rejects_corruption() {
        let expected = graph(5);
        let encoded = encode_graph(&expected).unwrap();
        assert_eq!(decode_graph(&encoded).unwrap(), expected);
        let mut corrupt = encoded;
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(matches!(
            decode_graph(&corrupt),
            Err(HnswError::InvalidHeader)
        ));
    }

    #[test]
    fn graph_chain_publishes_reopens_and_validates_topology() {
        let directory = tempfile::tempdir().unwrap();
        let database = DatabaseFile::create(
            directory.path().join("hnsw-graph.coh"),
            CreateOptions::default(),
        )
        .unwrap();
        let pool = BufferPool::new(database, 2).unwrap();
        let expected = graph(512);
        let published = publish_graph(&pool, &expected).unwrap();
        let (actual, pages) = open_graph(&pool, published.root).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(pages, published.pages);

        let mut invalid = graph(3);
        invalid.nodes[0].neighbors[0].clear();
        assert!(matches!(
            invalid.validate(),
            Err(HnswError::InvalidTopology)
        ));
    }
}
