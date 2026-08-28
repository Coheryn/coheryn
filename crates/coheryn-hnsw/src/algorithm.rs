use crate::{HnswBuildMetadata, HnswError, HnswGraph, HnswNode, MAX_GRAPH_LEVEL, MAX_GRAPH_NODES};
use coheryn_vector::{
    exact_distance, DenseVector, ScoredVector, TypedVector, VectorRecord, VectorReference,
    VectorType,
};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

/// Maximum accepted query breadth for one HNSW traversal.
pub const MAX_SEARCH_EF: usize = 1_048_576;

/// Result of one bounded approximate graph traversal.
#[derive(Clone, Debug, PartialEq)]
pub struct HnswSearchReport {
    /// Canonically ordered approximate nearest records.
    pub matches: Vec<ScoredVector>,
    /// Stable graph generation used for this result.
    pub build_generation: u64,
    /// Configured base-layer candidate breadth.
    pub ef_search: usize,
    /// Distinct graph nodes whose distance was evaluated.
    pub nodes_visited: usize,
    /// Total exact metric evaluations, including upper-layer revisits.
    pub distance_evaluations: usize,
}

/// Builds a deterministic multilayer HNSW graph over authoritative records.
///
/// Records must be in strict reference order and exactly match the build's
/// segment identity and complete vector type. Level assignment is derived from
/// persistent identities, while insertion uses bounded `ef_construction`
/// search and deterministic distance/reference tie-breaking.
///
/// # Errors
///
/// Rejects invalid metadata, source ordering/type/identity, distance failures,
/// excessive input, or a graph that violates persistent topology invariants.
pub fn build_graph(
    metadata: HnswBuildMetadata,
    records: &[VectorRecord],
) -> Result<HnswGraph, HnswError> {
    validate_records(metadata.segment_id, metadata.vector_type, records)?;
    if records.len() > MAX_GRAPH_NODES {
        return Err(HnswError::InvalidNodeCount);
    }
    let levels: Vec<_> = records
        .iter()
        .map(|record| deterministic_level(metadata, record.reference()))
        .collect();
    let mut nodes: Vec<_> = records
        .iter()
        .zip(&levels)
        .map(|(record, level)| HnswNode {
            reference: record.reference(),
            neighbors: vec![Vec::new(); usize::from(*level) + 1],
        })
        .collect();
    let mut entry = 0_usize;
    let mut maximum_level = levels[0];
    for inserted in 1..records.len() {
        insert_node(
            &mut nodes,
            records,
            inserted,
            &mut entry,
            &mut maximum_level,
            metadata,
            &levels,
        )?;
    }
    let graph = HnswGraph {
        index_id: metadata.index_id,
        segment_id: metadata.segment_id,
        source_root: metadata.source_root,
        vector_type: metadata.vector_type,
        parameters: metadata.parameters,
        build_generation: metadata.build_generation,
        applied_commit_sequence: metadata.applied_commit_sequence,
        entry_point: nodes[entry].reference,
        nodes,
    };
    graph.validate()?;
    Ok(graph)
}

/// Traverses one validated HNSW graph with bounded candidate state.
///
/// # Errors
///
/// Rejects zero `k`, `ef_search < k`, excessive breadth, graph/source
/// disagreement, incompatible query type, or exact metric failures.
pub fn search_graph(
    graph: &HnswGraph,
    records: &[VectorRecord],
    query: &DenseVector,
    k: usize,
    ef_search: usize,
) -> Result<HnswSearchReport, HnswError> {
    if k == 0 || ef_search < k || ef_search > MAX_SEARCH_EF {
        return Err(HnswError::InvalidSearchParameters);
    }
    graph.validate()?;
    validate_records(graph.segment_id, graph.vector_type, records)?;
    if graph.nodes.len() != records.len()
        || graph
            .nodes
            .iter()
            .zip(records)
            .any(|(node, record)| node.reference != record.reference())
    {
        return Err(HnswError::SourceMismatch);
    }
    let query = TypedVector::new(graph.vector_type, query)?;
    let entry = graph
        .nodes
        .binary_search_by_key(&graph.entry_point, |node| node.reference)
        .map_err(|_| HnswError::InvalidEntryPoint)?;
    let maximum_level = graph.nodes[entry].neighbors.len() - 1;
    let mut visited_all = HashSet::new();
    let mut evaluations = 0_usize;
    let mut current = entry;
    for level in (1..=maximum_level).rev() {
        current = greedy_descent(
            &graph.nodes,
            records,
            query,
            current,
            level,
            records.len(),
            &mut visited_all,
            &mut evaluations,
        )?;
    }
    let mut nearest = search_layer(
        &graph.nodes,
        records,
        query,
        current,
        0,
        ef_search.min(records.len()),
        records.len(),
        &mut visited_all,
        &mut evaluations,
    )?;
    nearest.truncate(k.min(nearest.len()));
    Ok(HnswSearchReport {
        matches: nearest
            .into_iter()
            .map(|point| ScoredVector {
                reference: point.reference,
                distance: point.distance,
            })
            .collect(),
        build_generation: graph.build_generation,
        ef_search,
        nodes_visited: visited_all.len(),
        distance_evaluations: evaluations,
    })
}

#[allow(clippy::too_many_arguments)] // Insertion state is explicit and allocation-free.
fn insert_node(
    nodes: &mut [HnswNode],
    records: &[VectorRecord],
    inserted: usize,
    entry: &mut usize,
    maximum_level: &mut u16,
    metadata: HnswBuildMetadata,
    levels: &[u16],
) -> Result<(), HnswError> {
    let query = TypedVector::new(metadata.vector_type, records[inserted].vector())?;
    let mut visited_all = HashSet::new();
    let mut evaluations = 0_usize;
    let mut current = *entry;
    for level in ((levels[inserted] + 1)..=*maximum_level).rev() {
        current = greedy_descent(
            nodes,
            records,
            query,
            current,
            usize::from(level),
            inserted,
            &mut visited_all,
            &mut evaluations,
        )?;
    }
    let shared_maximum = levels[inserted].min(*maximum_level);
    for level in (0..=shared_maximum).rev() {
        let candidates = search_layer(
            nodes,
            records,
            query,
            current,
            usize::from(level),
            usize::try_from(metadata.parameters.ef_construction)
                .unwrap_or(usize::MAX)
                .min(inserted),
            inserted,
            &mut visited_all,
            &mut evaluations,
        )?;
        if let Some(nearest) = candidates.first() {
            current = nearest.index;
        }
        let degree = degree_limit(metadata.parameters.m, usize::from(level));
        let mut selected: Vec<_> = candidates
            .into_iter()
            .take(degree)
            .map(|point| point.index)
            .collect();
        if level == 0 && !selected.contains(&(inserted - 1)) {
            selected.push(inserted - 1);
        }
        connect(
            nodes,
            records,
            inserted,
            &selected,
            usize::from(level),
            degree,
        )?;
    }
    if levels[inserted] > *maximum_level {
        *entry = inserted;
        *maximum_level = levels[inserted];
    }
    Ok(())
}

fn deterministic_level(metadata: HnswBuildMetadata, reference: VectorReference) -> u16 {
    let mut state = metadata.index_id
        ^ metadata.build_generation.rotate_left(17)
        ^ reference.segment_id().rotate_left(31)
        ^ reference.vector_id().get().rotate_left(43)
        ^ reference.generation().rotate_left(7);
    state = splitmix64(state);
    let mut level = 0_u16;
    while level < MAX_GRAPH_LEVEL && state % u64::from(metadata.parameters.m) == 0 {
        level += 1;
        state = splitmix64(state);
    }
    level
}

const fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn validate_records(
    segment_id: u64,
    vector_type: VectorType,
    records: &[VectorRecord],
) -> Result<(), HnswError> {
    if segment_id == 0 || records.is_empty() {
        return Err(HnswError::InvalidNodeCount);
    }
    let mut prior = None;
    for record in records {
        if record.reference().segment_id() != segment_id
            || record.vector_type() != vector_type
            || prior.is_some_and(|reference| reference >= record.reference())
        {
            return Err(HnswError::SourceMismatch);
        }
        prior = Some(record.reference());
    }
    Ok(())
}

fn degree_limit(m: u16, level: usize) -> usize {
    if level == 0 {
        usize::from(m) * 2
    } else {
        usize::from(m)
    }
}

fn connect(
    nodes: &mut [HnswNode],
    records: &[VectorRecord],
    source: usize,
    targets: &[usize],
    level: usize,
    degree: usize,
) -> Result<(), HnswError> {
    for target in targets {
        if *target == source || nodes[*target].neighbors.len() <= level {
            continue;
        }
        let target_reference = nodes[*target].reference;
        let source_reference = nodes[source].reference;
        nodes[source].neighbors[level].push(target_reference);
        nodes[*target].neighbors[level].push(source_reference);
    }
    canonicalize(&mut nodes[source].neighbors[level]);
    prune(nodes, records, source, level, degree)?;
    for target in targets {
        if nodes[*target].neighbors.len() > level {
            canonicalize(&mut nodes[*target].neighbors[level]);
            prune(nodes, records, *target, level, degree)?;
        }
    }
    Ok(())
}

fn prune(
    nodes: &mut [HnswNode],
    records: &[VectorRecord],
    source: usize,
    level: usize,
    degree: usize,
) -> Result<(), HnswError> {
    if nodes[source].neighbors[level].len() <= degree {
        return Ok(());
    }
    let query = TypedVector::new(records[source].vector_type(), records[source].vector())?;
    let mut protected = Vec::new();
    let mut candidates = Vec::new();
    for reference in nodes[source].neighbors[level].iter().copied() {
        let index = record_index(records, reference)?;
        let point = scored_point(query, records, index)?;
        if level == 0 && source.abs_diff(index) == 1 {
            protected.push(point);
        } else {
            candidates.push(point);
        }
    }
    protected.sort();
    candidates.sort();
    let mut retained: Vec<_> = protected
        .into_iter()
        .chain(candidates)
        .take(degree)
        .map(|point| point.reference)
        .collect();
    retained.sort_unstable();
    let removed: Vec<_> = nodes[source].neighbors[level]
        .iter()
        .copied()
        .filter(|reference| retained.binary_search(reference).is_err())
        .collect();
    nodes[source].neighbors[level] = retained;
    if level == 0 {
        let source_reference = nodes[source].reference;
        for reference in removed {
            let target = record_index(records, reference)?;
            if nodes[target].neighbors.len() > level {
                nodes[target].neighbors[level].retain(|value| *value != source_reference);
            }
        }
    }
    Ok(())
}

fn canonicalize(references: &mut Vec<VectorReference>) {
    references.sort_unstable();
    references.dedup();
}

#[allow(clippy::too_many_arguments)] // Search accounting and construction bounds are explicit.
fn greedy_descent(
    nodes: &[HnswNode],
    records: &[VectorRecord],
    query: TypedVector<'_>,
    start: usize,
    level: usize,
    node_limit: usize,
    visited_all: &mut HashSet<usize>,
    evaluations: &mut usize,
) -> Result<usize, HnswError> {
    let mut current = scored_point_counted(query, records, start, visited_all, evaluations)?;
    loop {
        let mut improved = current;
        for reference in &nodes[current.index].neighbors[level] {
            let index = record_index(records, *reference)?;
            if index >= node_limit {
                continue;
            }
            let candidate = scored_point_counted(query, records, index, visited_all, evaluations)?;
            if candidate < improved {
                improved = candidate;
            }
        }
        if improved.index == current.index {
            return Ok(current.index);
        }
        current = improved;
    }
}

#[allow(clippy::too_many_arguments)] // Search accounting and construction bounds are explicit.
fn search_layer(
    nodes: &[HnswNode],
    records: &[VectorRecord],
    query: TypedVector<'_>,
    entry: usize,
    level: usize,
    ef: usize,
    node_limit: usize,
    visited_all: &mut HashSet<usize>,
    evaluations: &mut usize,
) -> Result<Vec<SearchPoint>, HnswError> {
    let entry = scored_point_counted(query, records, entry, visited_all, evaluations)?;
    let mut visited = HashSet::from([entry.index]);
    let mut candidates = BinaryHeap::from([Reverse(entry)]);
    let mut nearest = BinaryHeap::from([entry]);
    while let Some(Reverse(current)) = candidates.pop() {
        if nearest.len() >= ef && nearest.peek().is_some_and(|worst| current > *worst) {
            break;
        }
        for reference in &nodes[current.index].neighbors[level] {
            let index = record_index(records, *reference)?;
            if index >= node_limit || !visited.insert(index) {
                continue;
            }
            let point = scored_point_counted(query, records, index, visited_all, evaluations)?;
            if nearest.len() < ef || nearest.peek().is_some_and(|worst| point < *worst) {
                candidates.push(Reverse(point));
                nearest.push(point);
                if nearest.len() > ef {
                    nearest.pop();
                }
            }
        }
    }
    let mut output: Vec<_> = nearest.into_iter().collect();
    output.sort();
    Ok(output)
}

fn scored_point_counted(
    query: TypedVector<'_>,
    records: &[VectorRecord],
    index: usize,
    visited_all: &mut HashSet<usize>,
    evaluations: &mut usize,
) -> Result<SearchPoint, HnswError> {
    visited_all.insert(index);
    *evaluations = evaluations.checked_add(1).ok_or(HnswError::GraphTooLarge)?;
    scored_point(query, records, index)
}

fn scored_point(
    query: TypedVector<'_>,
    records: &[VectorRecord],
    index: usize,
) -> Result<SearchPoint, HnswError> {
    let record = records.get(index).ok_or(HnswError::SourceMismatch)?;
    let candidate = TypedVector::new(record.vector_type(), record.vector())?;
    Ok(SearchPoint {
        distance: exact_distance(query, candidate)?,
        reference: record.reference(),
        index,
    })
}

fn record_index(records: &[VectorRecord], reference: VectorReference) -> Result<usize, HnswError> {
    records
        .binary_search_by_key(&reference, VectorRecord::reference)
        .map_err(|_| HnswError::SourceMismatch)
}

#[derive(Clone, Copy, Debug)]
struct SearchPoint {
    distance: f64,
    reference: VectorReference,
    index: usize,
}

impl PartialEq for SearchPoint {
    fn eq(&self, other: &Self) -> bool {
        self.distance.to_bits() == other.distance.to_bits() && self.reference == other.reference
    }
}

impl Eq for SearchPoint {}

impl PartialOrd for SearchPoint {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SearchPoint {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.reference.cmp(&other.reference))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HnswParameters;
    use coheryn_page::PageId;
    use coheryn_vector::{
        exact_top_k, DistanceMetric, NormalizationPolicy, VectorCandidate, VectorElementType,
        VectorId, VectorSpaceId,
    };

    fn fixture(count: u64) -> (HnswBuildMetadata, Vec<VectorRecord>) {
        let vector_type = VectorType::new(
            VectorElementType::F32,
            8,
            DistanceMetric::SquaredEuclidean,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([5; 32]).unwrap(),
        )
        .unwrap();
        let metadata = HnswBuildMetadata {
            index_id: 19,
            segment_id: 17,
            source_root: PageId(23),
            vector_type,
            parameters: HnswParameters::new(8, 64).unwrap(),
            build_generation: 1,
            applied_commit_sequence: 0,
        };
        let records = (1..=count)
            .map(|id| {
                let mut state = splitmix64(id);
                let values: Vec<_> = (0..8)
                    .map(|_| {
                        state = splitmix64(state);
                        let sample = u16::try_from(state >> 48).unwrap();
                        f32::from(sample) / f32::from(u16::MAX)
                    })
                    .collect();
                VectorRecord::new(
                    VectorReference::new(17, VectorId::new(id).unwrap(), 1).unwrap(),
                    vector_type,
                    [u8::try_from(id % 251).unwrap(); 32],
                    DenseVector::from_f32(&values).unwrap(),
                )
                .unwrap()
            })
            .collect();
        (metadata, records)
    }

    #[test]
    fn multilayer_build_is_deterministic_and_search_is_bounded() {
        let (metadata, records) = fixture(256);
        let first = build_graph(metadata, &records).unwrap();
        let second = build_graph(metadata, &records).unwrap();
        assert_eq!(first, second);
        assert!(first.nodes.iter().any(|node| node.neighbors.len() > 1));
        let query = records[91].vector();
        let report = search_graph(&first, &records, query, 10, 64).unwrap();
        assert_eq!(report.matches[0].reference, records[91].reference());
        assert_eq!(report.matches.len(), 10);
        assert!(report.nodes_visited < records.len());
        assert_eq!(report.build_generation, 1);
        assert!(matches!(
            search_graph(&first, &records, query, 10, 9),
            Err(HnswError::InvalidSearchParameters)
        ));
    }

    #[test]
    fn published_recall_fixture_meets_point_nine_five_at_ten() {
        let (metadata, records) = fixture(512);
        let graph = build_graph(metadata, &records).unwrap();
        let candidates: Vec<_> = records
            .iter()
            .map(|record| {
                VectorCandidate::new(
                    record.reference(),
                    TypedVector::new(metadata.vector_type, record.vector()).unwrap(),
                )
            })
            .collect();
        let mut recalled = 0_usize;
        let mut expected = 0_usize;
        for query_index in (3..records.len()).step_by(17).take(20) {
            let query =
                TypedVector::new(metadata.vector_type, records[query_index].vector()).unwrap();
            let exact = exact_top_k(query, &candidates, 10).unwrap();
            let approximate =
                search_graph(&graph, &records, records[query_index].vector(), 10, 128).unwrap();
            recalled += approximate
                .matches
                .iter()
                .filter(|value| {
                    exact
                        .iter()
                        .any(|oracle| oracle.reference == value.reference)
                })
                .count();
            expected += exact.len();
        }
        assert!(
            recalled * 100 >= expected * 95,
            "Recall@10 retained {recalled} of {expected} oracle results"
        );
    }
}
