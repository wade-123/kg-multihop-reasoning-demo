"""Path search algorithms: greedy, beam, A*, MCTS and feature-based reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .graph import Edge, KnowledgeGraph
from .semantic import QueryAnalysis, SemanticProxy


@dataclass(frozen=True)
class Path:
    nodes: Tuple[str, ...]
    relations: Tuple[str, ...]

    def extend(self, edge: Edge) -> "Path":
        return Path(self.nodes + (edge.target,), self.relations + (edge.relation,))

    def key(self) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        return self.nodes, self.relations


@dataclass
class SearchTrace:
    visited: int = 0
    expanded: int = 0
    simulations: int = 0
    note: str = ""
    pool: List[Path] = field(default_factory=list, repr=False)


class PathScorer:
    """Weighted combination of semantic, coverage, contrastive and length cues."""

    FEATURE_NAMES = ("semantic", "coverage", "contrastive", "order", "length")
    DEFAULT_WEIGHTS = (0.36, 0.22, 0.14, 0.16, 0.12)

    def __init__(self, semantic: SemanticProxy, weights: Optional[Sequence[float]] = None):
        self.semantic = semantic
        if weights is None:
            weights = self.DEFAULT_WEIGHTS
        self.weights = self._normalize(weights)

    @staticmethod
    def _normalize(weights: Sequence[float]) -> Tuple[float, ...]:
        clipped = [max(0.0, float(value)) for value in weights]
        total = sum(clipped) or 1.0
        return tuple(value / total for value in clipped)

    def set_weights(self, weights: Sequence[float]) -> None:
        self.weights = self._normalize(weights)

    def features(self, path: Path, analysis: QueryAnalysis) -> List[float]:
        if not path.relations:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        semantic = self.semantic.path_similarity(path.relations, analysis.query_core)
        coverage = self.semantic.coverage(path.relations, analysis.query_core)
        relation_scores = [
            self.semantic.relation_similarity(relation, analysis.query_core)
            for relation in path.relations
        ]
        mean_relation = sum(relation_scores) / len(relation_scores)
        negatives = [
            self.semantic.relation_similarity(relation, analysis.query_core)
            for relation in self.semantic.relation_names
            if relation not in path.relations
        ]
        hardest_negative = max(negatives) if negatives else 0.0
        contrastive = max(0.0, min(1.0, (mean_relation - hardest_negative + 1.0) / 2.0))
        order = self.semantic.order_consistency(path.relations, analysis.query_core)
        length_prior = math.exp(-0.35 * max(0, len(path.relations) - 1))
        return [semantic, coverage, contrastive, order, length_prior]

    def score(self, path: Path, analysis: QueryAnalysis) -> float:
        features = self.features(path, analysis)
        return sum(weight * value for weight, value in zip(self.weights, features))

    def partial_score(self, path: Path, analysis: QueryAnalysis) -> float:
        if not path.relations:
            return 0.0
        features = self.features(path, analysis)
        return sum(weight * value for weight, value in zip(self.weights, features))

    def type_bonus(self, graph: KnowledgeGraph, path: Path, analysis: QueryAnalysis) -> float:
        if not path.nodes or analysis.target_type is None:
            return 0.0
        return 0.12 if graph.node_type(path.nodes[-1]) == analysis.target_type else 0.0

    def rank(
        self,
        paths: Iterable[Path],
        analysis: QueryAnalysis,
        graph: KnowledgeGraph,
    ) -> List[Tuple[float, Path]]:
        unique: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], Path] = {}
        for path in paths:
            if path.nodes and graph.node_type(path.nodes[-1]) == analysis.target_type:
                unique.setdefault(path.key(), path)
        scored = [(self.score(path, analysis), path) for path in unique.values()]
        scored.sort(key=lambda item: (-item[0], len(item[1].relations), item[1].nodes))
        return scored


def _valid_starts(graph: KnowledgeGraph, analysis: QueryAnalysis, type_dist: Dict[str, int]) -> List[str]:
    if analysis.target_type is None:
        return []
    valid = []
    for anchor in analysis.anchors:
        if graph.node_type(anchor) in type_dist:
            valid.append(anchor)
    return valid


def greedy_search(
    graph: KnowledgeGraph,
    semantic: SemanticProxy,
    scorer: PathScorer,
    analysis: QueryAnalysis,
    max_hops: int = 3,
) -> Tuple[Optional[Path], SearchTrace]:
    trace = SearchTrace()
    if analysis.target_type is None:
        return None, trace
    type_dist = graph.type_distances(analysis.target_type)
    completed: List[Path] = []
    for anchor in _valid_starts(graph, analysis, type_dist):
        path = Path((anchor,), ())
        trace.visited += 1
        for _ in range(max_hops):
            choices: List[Tuple[float, Edge]] = []
            for edge in graph.neighbors(path.nodes[-1]):
                if edge.target in path.nodes:
                    continue
                child_type = graph.node_type(edge.target)
                if child_type not in type_dist:
                    continue
                score = semantic.relation_similarity(edge.relation, analysis.query_core)
                score += 0.12 / (1.0 + type_dist[child_type])
                choices.append((score, edge))
            if not choices:
                break
            choices.sort(key=lambda item: (-item[0], item[1].target))
            best_edge = choices[0][1]
            path = path.extend(best_edge)
            trace.expanded += 1
            trace.visited += 1
            if graph.node_type(path.nodes[-1]) == analysis.target_type:
                completed.append(path)
    if not completed:
        return None, trace
    trace.pool = list(completed)
    ranked = scorer.rank(completed, analysis, graph)
    return (ranked[0][1] if ranked else None), trace


def beam_search(
    graph: KnowledgeGraph,
    semantic: SemanticProxy,
    scorer: PathScorer,
    analysis: QueryAnalysis,
    max_hops: int = 3,
    width: int = 4,
) -> Tuple[Optional[Path], SearchTrace]:
    trace = SearchTrace()
    if analysis.target_type is None:
        return None, trace
    type_dist = graph.type_distances(analysis.target_type)
    starts = _valid_starts(graph, analysis, type_dist)
    states: List[Tuple[float, Path]] = [(0.0, Path((anchor,), ())) for anchor in starts]
    trace.visited += len(states)
    completed: List[Path] = []
    for _depth in range(max_hops):
        expanded: List[Tuple[float, Path]] = []
        for _score, path in states:
            for edge in graph.neighbors(path.nodes[-1]):
                if edge.target in path.nodes:
                    continue
                child_type = graph.node_type(edge.target)
                if child_type not in type_dist:
                    continue
                child = path.extend(edge)
                trace.expanded += 1
                trace.visited += 1
                if child_type == analysis.target_type:
                    completed.append(child)
                prior = scorer.partial_score(child, analysis) - 0.18 * type_dist[child_type]
                expanded.append((prior, child))
        expanded.sort(key=lambda item: (-item[0], len(item[1].relations), item[1].nodes))
        states = expanded[:width]
        if not states:
            break
    if not completed:
        return None, trace
    trace.pool = list(completed)
    ranked = scorer.rank(completed, analysis, graph)
    return (ranked[0][1] if ranked else None), trace


def astar_search(
    graph: KnowledgeGraph,
    semantic: SemanticProxy,
    scorer: PathScorer,
    analysis: QueryAnalysis,
    max_hops: int = 3,
    max_expansions: int = 300,
) -> Tuple[Optional[Path], SearchTrace]:
    trace = SearchTrace()
    if analysis.target_type is None:
        return None, trace
    type_dist = graph.type_distances(analysis.target_type)
    starts = _valid_starts(graph, analysis, type_dist)
    if not starts:
        return None, trace
    counter = 0
    frontier: List[Tuple[float, int, float, Path]] = []
    for anchor in starts:
        g = 0.0
        # Every graph edge costs at least 0.25 in g, so 0.25 * schema distance
        # is an admissible heuristic for this weighted A* formulation.
        h = 0.25 * type_dist[graph.node_type(anchor)]
        heapq.heappush(frontier, (g + h, counter, g, Path((anchor,), ())))
        counter += 1
    best_g: Dict[Tuple[str, int], float] = {}
    completed: List[Path] = []
    while frontier and trace.expanded < max_expansions:
        _f, _order, g, path = heapq.heappop(frontier)
        trace.visited += 1
        node = path.nodes[-1]
        node_type = graph.node_type(node)
        depth = len(path.relations)
        state_key = (node, depth)
        if best_g.get(state_key, math.inf) < g:
            continue
        if node_type == analysis.target_type and depth > 0:
            completed.append(path)
        if depth >= max_hops:
            continue
        trace.expanded += 1
        for edge in graph.neighbors(node):
            if edge.target in path.nodes:
                continue
            child_type = graph.node_type(edge.target)
            if child_type not in type_dist:
                continue
            rel_sim = semantic.relation_similarity(edge.relation, analysis.query_core)
            step_cost = 0.75 * (1.0 - rel_sim) + 0.25
            child = path.extend(edge)
            child_g = g + step_cost
            child_key = (edge.target, depth + 1)
            if child_g >= best_g.get(child_key, math.inf):
                continue
            best_g[child_key] = child_g
            heuristic = 0.25 * type_dist[child_type]
            heapq.heappush(frontier, (child_g + heuristic, counter, child_g, child))
            counter += 1
    trace.note = f"frontier_remaining={len(frontier)}"
    if not completed:
        return None, trace
    trace.pool = list(completed)
    ranked = scorer.rank(completed, analysis, graph)
    return (ranked[0][1] if ranked else None), trace


class _MCTSNode:
    __slots__ = ("path", "parent", "children", "untried", "visits", "value")

    def __init__(self, path: Path, parent: Optional["_MCTSNode"], untried: List[Edge]):
        self.path = path
        self.parent = parent
        self.children: List["_MCTSNode"] = []
        self.untried = untried
        self.visits = 0
        self.value = 0.0


def mcts_search(
    graph: KnowledgeGraph,
    semantic: SemanticProxy,
    scorer: PathScorer,
    analysis: QueryAnalysis,
    max_hops: int = 3,
    simulations: int = 64,
    seed: int = 7,
) -> Tuple[Optional[Path], SearchTrace]:
    trace = SearchTrace()
    if analysis.target_type is None:
        return None, trace
    rng = random.Random(seed)
    type_dist = graph.type_distances(analysis.target_type)
    starts = _valid_starts(graph, analysis, type_dist)
    if not starts:
        return None, trace

    if len(starts) == 1:
        root_path = Path((starts[0],), ())
    else:
        # A virtual empty path whose edges encode anchor selection.
        root_path = Path((), ())

    def untried_for(path: Path) -> List[Edge]:
        if not path.nodes:
            return [Edge("__root__", "__anchor__", anchor) for anchor in starts]
        if len(path.relations) >= max_hops:
            return []
        options: List[Edge] = []
        for edge in graph.neighbors(path.nodes[-1]):
            if edge.target in path.nodes:
                continue
            if graph.node_type(edge.target) not in type_dist:
                continue
            options.append(edge)
        return options

    def extend(path: Path, edge: Edge) -> Path:
        if not path.nodes:
            return Path((edge.target,), ())
        return path.extend(edge)

    root = _MCTSNode(root_path, None, untried_for(root_path))
    completed: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], Path] = {}

    def rollout(path: Path) -> Tuple[Path, float]:
        current = path
        best_path: Optional[Path] = None
        best_score = -1.0
        if current.nodes and graph.node_type(current.nodes[-1]) == analysis.target_type:
            best_path = current
            best_score = scorer.score(current, analysis)
        while len(current.relations) < max_hops:
            choices: List[Tuple[float, Edge]] = []
            for edge in untried_for(current):
                if edge.relation == "__anchor__":
                    continue
                child_type = graph.node_type(edge.target)
                rel_sim = semantic.relation_similarity(edge.relation, analysis.query_core)
                score = rel_sim + 0.16 / (1.0 + type_dist[child_type]) + rng.uniform(0.0, 0.05)
                choices.append((score, edge))
            if not choices:
                break
            choices.sort(key=lambda item: (-item[0], item[1].target))
            edge = choices[0][1] if rng.random() < 0.82 else rng.choice(choices)[1]
            current = current.extend(edge)
            if graph.node_type(current.nodes[-1]) == analysis.target_type:
                current_score = scorer.score(current, analysis)
                if current_score > best_score:
                    best_path, best_score = current, current_score
        if best_path is not None:
            return best_path, best_score
        return current, -0.08

    for _ in range(simulations):
        node = root
        # Selection
        while not node.untried and node.children:
            node = max(
                node.children,
                key=lambda child: child.value / max(1, child.visits)
                + 1.15 * math.sqrt(math.log(max(1, node.visits)) / max(1, child.visits)),
            )
        # Expansion
        if node.untried:
            edge = node.untried.pop(rng.randrange(len(node.untried)))
            child_path = extend(node.path, edge)
            child = _MCTSNode(child_path, node, untried_for(child_path))
            node.children.append(child)
            node = child
        # Simulation
        final_path, reward = rollout(node.path)
        trace.simulations += 1
        if final_path.nodes and graph.node_type(final_path.nodes[-1]) == analysis.target_type:
            completed[final_path.key()] = final_path
        # Backpropagation
        cur: Optional[_MCTSNode] = node
        while cur is not None:
            cur.visits += 1
            cur.value += reward
            cur = cur.parent

    trace.visited = sum(1 for _ in completed)
    trace.expanded = root.visits
    if not completed:
        return None, trace
    trace.pool = list(completed.values())
    ranked = scorer.rank(completed.values(), analysis, graph)
    return (ranked[0][1] if ranked else None), trace
