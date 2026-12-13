use std::{
    cmp::{Ordering, Reverse},
    collections::{BinaryHeap, HashSet},
};

use crate::{Error, Graph, NodeIndex, NodeMeta, Result, vector::cosine_distance_unchecked};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub node_index: NodeIndex,
    pub distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        compare_candidates(self, other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_candidates(self, other)
    }
}

/// Searches and long-lived writers clear stamps in O(1) by advancing the
/// generation. Short-lived batch writers use a bitmap of at most 8 KiB,
/// then switch to sparse marks as soon as the graph outgrows it.
pub(crate) enum VisitedList {
    Stamps {
        stamps: Vec<u32>,
        generation: u32,
    },
    Bitmap {
        words: Vec<u64>,
        len: usize,
    },
    Sparse {
        visited: HashSet<NodeIndex>,
        len: usize,
    },
}

impl std::fmt::Debug for VisitedList {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = match self {
            Self::Stamps { stamps, .. } => stamps.len(),
            Self::Bitmap { len, .. } | Self::Sparse { len, .. } => *len,
        };
        formatter
            .debug_struct("VisitedList")
            .field("len", &len)
            .finish()
    }
}

impl VisitedList {
    pub(crate) fn new() -> Self {
        Self::Stamps {
            stamps: Vec::new(),
            generation: 0,
        }
    }

    pub(crate) fn for_batch() -> Self {
        Self::Bitmap {
            words: Vec::new(),
            len: 0,
        }
    }

    /// Starts a new layer. The graph may have grown since the previous hop.
    pub(crate) fn prepare(&mut self, node_count: usize) {
        match self {
            Self::Stamps { stamps, generation } => {
                if stamps.len() < node_count {
                    stamps.resize(node_count, 0);
                }
                *generation = generation.wrapping_add(1);
                if *generation == 0 {
                    stamps.fill(0);
                    *generation = 1;
                }
            }
            Self::Bitmap { .. } if node_count > 65_536 => {
                *self = Self::Sparse {
                    visited: HashSet::new(),
                    len: node_count,
                };
            }
            Self::Bitmap { words, len } => {
                *len = node_count;
                let needed = node_count.div_ceil(u64::BITS as usize);
                if needed > words.len() {
                    words.resize(needed.next_power_of_two(), 0);
                }
                words.fill(0);
            }
            Self::Sparse { visited, len } => {
                *len = node_count;
                visited.clear();
            }
        }
    }

    /// Returns whether the node was already seen, or `None` for an invalid
    /// neighbor. The bitmap's padded bits never represent valid nodes.
    pub(crate) fn mark(&mut self, node: NodeIndex) -> Option<bool> {
        match self {
            Self::Stamps { stamps, generation } => {
                let slot = stamps.get_mut(node as usize)?;
                let seen = *slot == *generation;
                *slot = *generation;
                Some(seen)
            }
            Self::Bitmap { words, len } => {
                if node as usize >= *len {
                    return None;
                }
                let word = &mut words[(node / u64::BITS) as usize];
                let mask = 1_u64 << (node % u64::BITS);
                let seen = *word & mask != 0;
                *word |= mask;
                Some(seen)
            }
            Self::Sparse { visited, len } => {
                ((node as usize) < *len).then(|| !visited.insert(node))
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct SearchResult {
    pub nearest: NodeIndex,
    pub candidates: Vec<Candidate>,
}

/// Graph view used by layer search. Implemented by the mutable construction
/// graph and by the memory-mapped snapshot.
pub(crate) trait SearchGraph {
    fn node_count(&self) -> NodeIndex;
    fn node(&self, node_index: NodeIndex) -> Option<NodeMeta>;
    fn neighbors(&self, level: u8, node_index: NodeIndex) -> impl Iterator<Item = NodeIndex> + '_;
    /// Check layer membership and score the vector in the same lookup.
    fn distance(&self, node: NodeIndex, level: u8, query: &[f32]) -> Result<f32>;
}

impl SearchGraph for Graph {
    fn node_count(&self) -> NodeIndex {
        Graph::node_count(self)
    }

    fn node(&self, node_index: NodeIndex) -> Option<NodeMeta> {
        Graph::node(self, node_index)
    }

    fn neighbors(&self, level: u8, node_index: NodeIndex) -> impl Iterator<Item = NodeIndex> + '_ {
        Graph::edges(self, level, node_index).iter().copied()
    }

    fn distance(&self, node: NodeIndex, level: u8, query: &[f32]) -> Result<f32> {
        Ok(cosine_distance_unchecked(
            self.vector_at(node, level)?,
            query,
        ))
    }
}

#[cfg(test)]
pub(crate) fn select_closest(mut candidates: Vec<Candidate>, max: usize) -> Vec<Candidate> {
    candidates.sort_by(compare_candidates);
    candidates.truncate(max);
    candidates
}

/// Malkov & Yashunin Alg. 4 / hnswlib `getNeighborsByHeuristic2`.
///
/// Candidates are considered nearest-first. A candidate is kept only when it
/// is at least as close to the query as to every already chosen neighbor, so
/// the selected set is more spatially diverse than raw nearest-`max`.
pub(crate) fn select_neighbors_heuristic(
    graph: &Graph,
    candidates: &[Candidate],
    max: usize,
) -> Vec<Candidate> {
    let mut ordered = candidates.to_vec();
    ordered.sort_by(compare_candidates);
    if max == 0 || ordered.is_empty() {
        return Vec::new();
    }
    if ordered.len() < max {
        return ordered;
    }

    let mut selected: Vec<Candidate> = Vec::with_capacity(max);
    for candidate in ordered {
        if selected.len() >= max {
            break;
        }
        let vector = graph.vector(candidate.node_index);
        let diverse = selected.iter().all(|chosen| {
            cosine_distance_unchecked(graph.vector(chosen.node_index), vector) >= candidate.distance
        });
        if diverse {
            selected.push(candidate);
        }
    }
    selected
}

fn compare_candidates(left: &Candidate, right: &Candidate) -> Ordering {
    left.distance
        .total_cmp(&right.distance)
        .then_with(|| left.node_index.cmp(&right.node_index))
}

fn insert_bounded(results: &mut Vec<Candidate>, candidate: Candidate, ef: usize) {
    if results.len() >= ef
        && compare_candidates(
            &candidate,
            results.last().expect("non-empty bounded results"),
        ) != Ordering::Less
    {
        return;
    }
    let position = results
        .binary_search_by(|probe| compare_candidates(probe, &candidate))
        .unwrap_or_else(|position| position);
    results.insert(position, candidate);
    results.truncate(ef);
}

#[cfg(test)]
pub(crate) fn search_layer<G>(
    graph: &G,
    entry_point: NodeIndex,
    level: u8,
    query: &[f32],
    ef: u32,
) -> Result<SearchResult>
where
    G: SearchGraph,
{
    let mut visited = VisitedList::new();
    search_layer_excluding(graph, entry_point, level, query, ef, None, &mut visited)
}

/// During construction the new node must not be visited, even for routing.
pub(crate) fn search_layer_excluding<G>(
    graph: &G,
    entry_point: NodeIndex,
    level: u8,
    query: &[f32],
    ef: u32,
    excluded: Option<NodeIndex>,
    visited: &mut VisitedList,
) -> Result<SearchResult>
where
    G: SearchGraph,
{
    walk_layer(graph, entry_point, level, query, ef, visited, |node| {
        if excluded == Some(node) {
            Visit::Skip
        } else {
            Visit::Include
        }
    })
}

enum Visit {
    Skip,
    RouteOnly,
    Include,
}

/// The frontier can route through any non-skipped node. Only eligible
/// candidates fill the result set and tighten the stopping distance.
fn walk_layer(
    graph: &impl SearchGraph,
    entry_point: NodeIndex,
    level: u8,
    query: &[f32],
    ef: u32,
    visited: &mut VisitedList,
    classify: impl Fn(NodeIndex) -> Visit,
) -> Result<SearchResult> {
    let entry_distance = graph.distance(entry_point, level, query)?;
    let ef = ef.min(graph.node_count()).max(1) as usize;
    visited.prepare(graph.node_count() as usize);
    let Some(seen) = visited.mark(entry_point) else {
        return Err(Error::InvalidNode(entry_point));
    };
    debug_assert!(!seen, "fresh generation must not have marked the entry");

    let mut frontier = BinaryHeap::with_capacity(ef);
    let mut results = Vec::new();

    let admission = classify(entry_point);
    if !matches!(admission, Visit::Skip) {
        let entry = Candidate {
            node_index: entry_point,
            distance: entry_distance,
        };
        frontier.push(Reverse(entry));
        if matches!(admission, Visit::Include) {
            insert_bounded(&mut results, entry, ef);
        }
    }

    while let Some(Reverse(current)) = frontier.pop() {
        if results.len() >= ef
            && compare_candidates(
                &current,
                results.last().expect("full result set is non-empty"),
            ) == Ordering::Greater
        {
            break;
        }

        for neighbor in graph.neighbors(level, current.node_index) {
            // Neighbors outside the stamp buffer are skipped (mmap safety).
            let Some(seen) = visited.mark(neighbor) else {
                continue;
            };
            if seen {
                continue;
            }
            let Ok(distance) = graph.distance(neighbor, level, query) else {
                continue;
            };
            let candidate = Candidate {
                node_index: neighbor,
                distance,
            };
            if results.len() < ef
                || compare_candidates(
                    &candidate,
                    results.last().expect("non-empty bounded results"),
                ) == Ordering::Less
            {
                // Avoid an ID lookup and caller predicate for neighbors
                // already outside the bound, regardless of eligibility.
                let admission = classify(neighbor);
                if matches!(admission, Visit::Skip) {
                    continue;
                }
                frontier.push(Reverse(candidate));
                if matches!(admission, Visit::Include) {
                    insert_bounded(&mut results, candidate, ef);
                }
            }
        }
    }

    debug_assert!(
        results.windows(2).all(|pair| pair[0] <= pair[1]),
        "insert_bounded keeps results nearest-first with node-index ties"
    );
    let nearest = results
        .first()
        .map_or(entry_point, |candidate| candidate.node_index);
    Ok(SearchResult {
        nearest,
        candidates: results,
    })
}

/// Greedy multi-layer descent. Only layer zero produces hits, so upper
/// layers remain unfiltered even when the entry point has been removed.
pub(crate) fn search_knn<G>(
    graph: &G,
    query: &[f32],
    k: usize,
    ef_search: u16,
    entry_point: Option<NodeIndex>,
    entry_level: u8,
    eligible: impl Fn(NodeIndex) -> bool,
) -> Result<Vec<Candidate>>
where
    G: SearchGraph,
{
    if k == 0 {
        return Ok(Vec::new());
    }
    let Some(mut entry_point) = entry_point else {
        return Ok(Vec::new());
    };

    let mut visited = VisitedList::new();
    let mut level = entry_level;
    while level > 0 {
        entry_point =
            search_layer_excluding(graph, entry_point, level, query, 1, None, &mut visited)?
                .nearest;
        level -= 1;
    }

    // HNSW / hnswlib expand the layer-0 candidate list to at least k so a
    // caller asking for more neighbors than `ef_search` still receives them.
    let requested = u32::try_from(k).unwrap_or(u32::MAX);
    let ef = u32::from(ef_search).max(requested);
    let result = walk_layer(graph, entry_point, 0, query, ef, &mut visited, |node| {
        if eligible(node) {
            Visit::Include
        } else {
            Visit::RouteOnly
        }
    })?;
    Ok(result.candidates.into_iter().take(k).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph_with_nodes<const D: usize>(vectors: &[[f32; D]]) -> Graph {
        let mut graph = Graph::new();
        for (index, vector) in vectors.iter().enumerate() {
            graph
                .insert_node(
                    index as u32,
                    index as u64 + 10,
                    0,
                    (index * D) as u32,
                    vector.as_slice().into(),
                )
                .unwrap();
        }
        graph
    }

    fn angle_vector(degrees: f32) -> [f32; 2] {
        let radians = degrees.to_radians();
        [radians.cos(), radians.sin()]
    }

    #[test]
    fn select_closest_keeps_nearest_neighbors() {
        let candidates = vec![
            Candidate {
                node_index: 3,
                distance: 0.4,
            },
            Candidate {
                node_index: 1,
                distance: 0.1,
            },
            Candidate {
                node_index: 2,
                distance: 0.1,
            },
            Candidate {
                node_index: 4,
                distance: 0.9,
            },
        ];
        let kept = select_closest(candidates, 2);
        assert_eq!(
            kept.iter()
                .map(|candidate| candidate.node_index)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
    }

    #[test]
    fn heuristic_keeps_a_more_diverse_set_than_nearest_m() {
        let query = angle_vector(0.0);
        let vectors = [angle_vector(5.0), angle_vector(6.0), angle_vector(-30.0)];
        let graph = graph_with_nodes(&vectors);
        let candidates = (0..3)
            .map(|node| Candidate {
                node_index: node,
                distance: cosine_distance_unchecked(graph.vector(node), &query),
            })
            .collect::<Vec<_>>();

        assert_eq!(
            select_closest(candidates.clone(), 2)
                .iter()
                .map(|candidate| candidate.node_index)
                .collect::<Vec<_>>(),
            vec![0, 1],
            "Alg. 3 keeps the two nearest (A, B)"
        );
        assert_eq!(
            select_neighbors_heuristic(&graph, &candidates, 2)
                .iter()
                .map(|candidate| candidate.node_index)
                .collect::<Vec<_>>(),
            vec![0, 2],
            "Alg. 4 keeps the diverse pair (A, C)"
        );
    }

    #[test]
    fn search_stays_in_entry_component() {
        let mut graph = graph_with_nodes(&[[1.0], [0.5], [0.0]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        let result = search_layer(&graph, 0, 0, &[1.0], 3).unwrap();
        assert!(
            result
                .candidates
                .iter()
                .all(|candidate| candidate.node_index != 2)
        );
    }

    #[test]
    fn greedy_descent_follows_improving_edges() {
        let mut graph = graph_with_nodes(&[[-1.0], [0.5], [1.0]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        graph.add_bidirectional_edge(0, 1, 2).unwrap();
        let result = search_layer(&graph, 0, 0, &[1.0], 1).unwrap();
        assert_eq!(result.nearest, 2);
        assert_eq!(result.candidates.len(), 1);
    }

    #[test]
    fn out_of_range_neighbors_are_skipped() {
        struct OversizedGraph(Graph);

        impl SearchGraph for OversizedGraph {
            fn node_count(&self) -> NodeIndex {
                self.0.node_count()
            }

            fn node(&self, node_index: NodeIndex) -> Option<NodeMeta> {
                self.0.node(node_index)
            }

            fn distance(&self, node: NodeIndex, level: u8, query: &[f32]) -> Result<f32> {
                self.0.distance(node, level, query)
            }

            fn neighbors(
                &self,
                level: u8,
                node_index: NodeIndex,
            ) -> impl Iterator<Item = NodeIndex> + '_ {
                self.0
                    .edges(level, node_index)
                    .iter()
                    .copied()
                    .chain(std::iter::once(u32::MAX))
            }
        }

        let mut graph = graph_with_nodes(&[[1.0], [0.0]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        let result = search_layer(&OversizedGraph(graph), 0, 0, &[1.0], 2).unwrap();
        assert_eq!(result.candidates.len(), 2);
    }

    #[test]
    fn search_knn_returns_k_when_larger_than_ef_search() {
        let mut graph = graph_with_nodes(&[[1.0], [0.5], [0.0], [-0.5]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        graph.add_bidirectional_edge(0, 1, 2).unwrap();
        graph.add_bidirectional_edge(0, 2, 3).unwrap();
        let candidates = search_knn(&graph, &[1.0], 4, 2, Some(0), 0, |_| true).unwrap();
        assert_eq!(candidates.len(), 4);
    }

    #[test]
    fn visited_list_marks_once_and_resets_on_wrap() {
        let mut visited = VisitedList::new();
        visited.prepare(2);
        assert_eq!(visited.mark(0), Some(false));
        assert_eq!(visited.mark(0), Some(true));
        assert_eq!(visited.mark(1), Some(false));
        assert_eq!(visited.mark(99), None);

        visited.prepare(2);
        assert_eq!(visited.mark(0), Some(false));
        assert_eq!(visited.mark(1), Some(false));

        let mut visited = VisitedList::Stamps {
            stamps: vec![1, 1],
            generation: u32::MAX,
        };
        visited.prepare(2);
        assert!(matches!(visited, VisitedList::Stamps { generation: 1, .. }));
        assert_eq!(visited.mark(1), Some(false));
        assert_eq!(visited.mark(0), Some(false));
        assert_eq!(visited.mark(0), Some(true));
    }

    #[test]
    fn batch_marks_reset_across_word_and_storage_boundaries() {
        let mut visited = VisitedList::for_batch();
        for len in [63_u32, 64, 65, 65_535, 65_536, 65_537] {
            visited.prepare(len as usize);
            for node in [0, len - 1] {
                assert_eq!(visited.mark(node), Some(false));
                assert_eq!(visited.mark(node), Some(true));
            }
            assert_eq!(visited.mark(len), None);
        }
        assert!(matches!(visited, VisitedList::Sparse { .. }));
    }

    #[test]
    fn large_batch_visit_marks_only_allocate_for_visited_nodes() {
        let mut visited = VisitedList::for_batch();
        visited.prepare(1_000_001);
        assert!(matches!(visited, VisitedList::Sparse { .. }));
        assert_eq!(visited.mark(1_000_000), Some(false));
        assert_eq!(visited.mark(1_000_000), Some(true));
        assert_eq!(visited.mark(1_000_001), None);
        visited.prepare(1_000_002);
        assert_eq!(visited.mark(1_000_000), Some(false));
        assert_eq!(visited.mark(1_000_001), Some(false));
    }

    #[test]
    fn search_breaks_distance_ties_by_node_index() {
        let mut graph = graph_with_nodes(&[[0.0], [1.0], [1.0]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        graph.add_bidirectional_edge(0, 0, 2).unwrap();
        let result = search_layer(&graph, 0, 0, &[1.0], 3).unwrap();
        let ids = result
            .candidates
            .iter()
            .map(|candidate| candidate.node_index)
            .collect::<Vec<_>>();
        assert_eq!(ids, vec![1, 2, 0]);
        assert_eq!(result.candidates[0].distance, result.candidates[1].distance);
    }

    #[test]
    fn excluded_node_is_not_returned() {
        let mut graph = graph_with_nodes(&[[1.0], [0.5], [0.0]]);
        graph.add_bidirectional_edge(0, 0, 1).unwrap();
        graph.add_bidirectional_edge(0, 1, 2).unwrap();
        let mut visited = VisitedList::new();
        let result =
            search_layer_excluding(&graph, 0, 0, &[1.0], 3, Some(2), &mut visited).unwrap();
        assert!(
            result
                .candidates
                .iter()
                .all(|candidate| candidate.node_index != 2)
        );
    }
}
