"""Knowledge-graph data model and small graph utilities."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str
    evidence: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
            "evidence": self.evidence,
        }


class KnowledgeGraph:
    """A small directed, typed multigraph loaded from JSON."""

    def __init__(self, nodes: Dict[str, Dict[str, Any]], edges: Iterable[Edge]):
        self.nodes = nodes
        self.edges = list(edges)
        self.adjacency: Dict[str, List[Edge]] = defaultdict(list)
        self.incoming: Dict[str, List[Edge]] = defaultdict(list)
        for edge in self.edges:
            self.adjacency[edge.source].append(edge)
            self.incoming[edge.target].append(edge)

    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        nodes = {item["id"]: item for item in payload["nodes"]}
        edges = [Edge(**item) for item in payload["edges"]]
        return cls(nodes, edges)

    def neighbors(self, node_id: str) -> List[Edge]:
        return self.adjacency.get(node_id, [])

    def name(self, node_id: str) -> str:
        return str(self.nodes[node_id]["name"])

    def node_type(self, node_id: str) -> str:
        return str(self.nodes[node_id]["type"])

    def type_distances(self, target_type: str) -> Dict[str, int]:
        """Minimum number of directed schema edges from each type to target_type.

        The type graph is a relaxation of the instance graph, so the resulting
        distance is an admissible heuristic for A* when every edge costs 1.
        """
        reverse: Dict[str, Set[str]] = defaultdict(set)
        for edge in self.edges:
            s_type = self.node_type(edge.source)
            t_type = self.node_type(edge.target)
            reverse[t_type].add(s_type)
        dist = {target_type: 0}
        queue = deque([target_type])
        while queue:
            cur = queue.popleft()
            for prev in reverse.get(cur, set()):
                if prev not in dist:
                    dist[prev] = dist[cur] + 1
                    queue.append(prev)
        return dist

    def stats(self) -> Dict[str, Any]:
        type_counts: Dict[str, int] = defaultdict(int)
        relation_counts: Dict[str, int] = defaultdict(int)
        for node in self.nodes.values():
            type_counts[str(node["type"])] += 1
        for edge in self.edges:
            relation_counts[edge.relation] += 1
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "types": dict(sorted(type_counts.items())),
            "relations": dict(sorted(relation_counts.items())),
        }
