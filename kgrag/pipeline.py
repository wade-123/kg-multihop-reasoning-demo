"""End-to-end reasoning pipeline with evidence, calibration and risk gate."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path as FilePath
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .calibration import PlattCalibrator
from .genetic import GeneticOptimizer, WeightGroup
from .graph import KnowledgeGraph
from .search import (
    Path,
    PathScorer,
    SearchTrace,
    astar_search,
    beam_search,
    greedy_search,
    mcts_search,
)
from .semantic import QueryAnalysis, SemanticProxy


MODE_LABELS = {
    "greedy": "贪心搜索",
    "beam": "集束搜索",
    "astar": "加权 A*",
    "mcts": "蒙特卡洛树搜索",
    "ensemble": "A*/MCTS/Beam 集成",
    "ensemble_ga": "集成 + 遗传算法权重",
    "hybrid_nogate": "完整重排 + 校准（无门控）",
    "hybrid": "完整混合推理（含风险门控）",
}


class ReasoningPipeline:
    def __init__(
        self,
        graph: KnowledgeGraph,
        calibrator: Optional[PlattCalibrator] = None,
        ga_weights: Optional[Sequence[float]] = None,
        max_hops: int = 3,
        mcts_simulations: int = 64,
        beam_width: int = 4,
    ):
        self.graph = graph
        self.semantic = SemanticProxy(graph)
        self.default_scorer = PathScorer(self.semantic)
        self.ga_scorer = PathScorer(self.semantic, ga_weights) if ga_weights is not None else None
        self.calibrator = calibrator or PlattCalibrator()
        self.max_hops = max_hops
        self.mcts_simulations = mcts_simulations
        self.beam_width = beam_width
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._edge_index = {
            (edge.source, edge.relation, edge.target): edge for edge in graph.edges
        }

    def _collect(self, analysis: QueryAnalysis) -> Dict[str, Any]:
        key = analysis.query
        if key in self._cache:
            return self._cache[key]
        greedy_path, greedy_trace = greedy_search(
            self.graph, self.semantic, self.default_scorer, analysis, self.max_hops
        )
        beam_path, beam_trace = beam_search(
            self.graph, self.semantic, self.default_scorer, analysis, self.max_hops, self.beam_width
        )
        astar_path, astar_trace = astar_search(
            self.graph, self.semantic, self.default_scorer, analysis, self.max_hops
        )
        mcts_path, mcts_trace = mcts_search(
            self.graph,
            self.semantic,
            self.default_scorer,
            analysis,
            self.max_hops,
            self.mcts_simulations,
        )
        union: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], Path] = {}
        for path in (
            beam_path,
            astar_path,
            mcts_path,
            *beam_trace.pool,
            *astar_trace.pool,
            *mcts_trace.pool,
        ):
            if path is not None:
                union[path.key()] = path
        payload = {
            "greedy": (greedy_path, greedy_trace),
            "beam": (beam_path, beam_trace),
            "astar": (astar_path, astar_trace),
            "mcts": (mcts_path, mcts_trace),
            "union": list(union.values()),
        }
        self._cache[key] = payload
        return payload

    def candidate_groups(self, queries: Sequence[Dict[str, Any]]) -> List[WeightGroup]:
        """Candidate features and correctness for GA on a dev split."""
        groups: List[WeightGroup] = []
        for item in queries:
            analysis = self.semantic.analyze(item["query"])
            paths = self._collect(analysis)["union"]
            gold = set(item.get("gold_answers", []))
            group: WeightGroup = []
            for path in paths:
                features = self.default_scorer.features(path, analysis)
                correct = path.nodes[-1] in gold
                group.append((features, correct))
            groups.append(group)
        return groups

    def fit(self, dev_queries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        groups = self.candidate_groups(dev_queries)
        optimizer = GeneticOptimizer(default_weights=self.default_scorer.weights)
        weights = optimizer.fit(groups)
        self.ga_scorer = PathScorer(self.semantic, weights)
        # Candidate-level calibration gives both positive and negative examples
        # from a small number of dev questions, avoiding degenerate all-positive
        # Platt fits when the search head is already accurate.
        scores: List[float] = []
        labels: List[int] = []
        for group in groups:
            for features, correct in group:
                scores.append(
                    sum(weight * value for weight, value in zip(weights, features))
                )
                labels.append(1 if correct else 0)
        self.calibrator.fit(scores, labels)
        # The decision threshold is selected at the query (top-1) level, while
        # Platt's slope/intercept use all candidate-level labels.
        top_scores: List[float] = []
        top_labels: List[int] = []
        for item, group in zip(dev_queries, groups):
            if not group:
                continue
            analysis = self.semantic.analyze(item["query"])
            ranked = self.ga_scorer.rank(self._collect(analysis)["union"], analysis, self.graph)
            if not ranked:
                continue
            score, path = ranked[0]
            top_scores.append(self.calibrator.predict(score))
            top_labels.append(1 if path.nodes[-1] in set(item.get("gold_answers", [])) else 0)
        threshold, coverage, precision = PlattCalibrator.select_threshold(
            top_scores, top_labels, min_precision=0.90
        )
        self.calibrator.threshold = max(0.5, threshold)
        if self.calibrator.report is not None:
            self.calibrator.report.threshold = self.calibrator.threshold
            self.calibrator.report.dev_coverage = coverage
            self.calibrator.report.dev_precision = precision
        return {
            "ga_weights": list(weights),
            "ga_history": optimizer.history,
            "calibration": self.calibrator.to_dict(),
            "dev_candidates": sum(len(group) for group in groups),
        }

    def _path_payload(self, path: Path, score: float, analysis: QueryAnalysis) -> Dict[str, Any]:
        nodes = []
        for node_id in path.nodes:
            node = self.graph.nodes[node_id]
            nodes.append(
                {
                    "id": node_id,
                    "name": node["name"],
                    "type": node["type"],
                    "description": node.get("description", ""),
                }
            )
        edges = []
        for index, relation in enumerate(path.relations):
            source = path.nodes[index]
            target = path.nodes[index + 1]
            edge = self._edge_index.get((source, relation, target))
            edges.append(
                {
                    "source": self.graph.name(source),
                    "source_id": source,
                    "relation": relation,
                    "target": self.graph.name(target),
                    "target_id": target,
                    "evidence": edge.evidence if edge and hasattr(edge, "evidence") else f"{self.graph.name(source)} —{relation}→ {self.graph.name(target)}",
                }
            )
        return {
            "nodes": nodes,
            "relations": list(path.relations),
            "edges": edges,
            "answer": nodes[-1]["name"] if nodes else None,
            "answer_type": nodes[-1]["type"] if nodes else None,
            "score": round(float(score), 6),
            "features": {
                name: round(value, 6)
                for name, value in zip(PathScorer.FEATURE_NAMES, self.ga_scorer.features(path, analysis) if self.ga_scorer else self.default_scorer.features(path, analysis))
            },
        }

    def _answer_payload(
        self,
        query: str,
        mode: str,
        analysis: QueryAnalysis,
        ranked: List[Tuple[float, Path]],
        trace: SearchTrace,
        latency_ms: float,
        abstained: bool,
        risk_flags: Sequence[str],
        confidence: float,
        answer: Optional[Path] = None,
        scored_by: Optional[PathScorer] = None,
    ) -> Dict[str, Any]:
        answer = answer or (ranked[0][1] if ranked else None)
        answer_score = next((score for score, path in ranked if path.key() == answer.key()), 0.0) if answer else 0.0
        scored_by = scored_by or self.default_scorer
        path_payload = self._path_payload(answer, answer_score, analysis) if answer else None
        if path_payload is not None:
            path_payload["features"] = {
                name: round(value, 6)
                for name, value in zip(PathScorer.FEATURE_NAMES, scored_by.features(answer, analysis))
            }
        ranked_answers: List[Dict[str, Any]] = []
        seen = set()
        for score, path in ranked:
            if path.nodes[-1] in seen:
                continue
            seen.add(path.nodes[-1])
            ranked_answers.append(
                {
                    "answer": self.graph.name(path.nodes[-1]),
                    "answer_id": path.nodes[-1],
                    "score": round(float(score), 6),
                    "path": [self.graph.name(node) for node in path.nodes],
                    "relations": list(path.relations),
                }
            )
        if answer and not abstained:
            evidence = "；".join(edge["evidence"] for edge in path_payload["edges"])
            explanation = (
                f"从“{self.graph.name(answer.nodes[0])}”出发，沿关系"
                f"“{' → '.join(answer.relations)}”得到答案“{self.graph.name(answer.nodes[-1])}”。"
                f"证据：{evidence}。校准置信度 {confidence:.2f}。"
            )
        elif abstained and answer is not None:
            explanation = (
                f"候选答案“{self.graph.name(answer.nodes[-1])}”未通过风险门控，"
                f"标记为：{', '.join(risk_flags) or 'UNKNOWN'}，系统选择不回答。"
            )
        else:
            explanation = "未检索到满足目标类型约束的完整证据路径，系统拒绝作答。"
        return {
            "query": query,
            "mode": mode,
            "mode_label": MODE_LABELS.get(mode, mode),
            "answer": self.graph.name(answer.nodes[-1]) if answer else None,
            "answer_id": answer.nodes[-1] if answer else None,
            "abstained": abstained,
            "confidence": round(float(max(0.0, min(1.0, confidence))), 6),
            "risk_flags": list(risk_flags),
            "explanation": explanation,
            "path": path_payload,
            "ranked_answers": ranked_answers,
            "anchors": [{"id": node_id, "name": self.graph.name(node_id)} for node_id in analysis.anchors],
            "target_type": analysis.target_type,
            "trace": {
                "visited": trace.visited,
                "expanded": trace.expanded,
                "simulations": trace.simulations,
                "note": trace.note,
            },
            "latency_ms": round(latency_ms, 3),
        }

    def answer(self, query: str, mode: str = "hybrid") -> Dict[str, Any]:
        start = time.perf_counter()
        analysis = self.semantic.analyze(query)
        if mode not in MODE_LABELS:
            raise ValueError(f"Unknown mode: {mode}")

        if not analysis.anchors or analysis.target_type is None:
            flags = []
            if not analysis.anchors:
                flags.append("ENTITY_NOT_LINKED")
            if analysis.target_type is None:
                flags.append("TARGET_TYPE_UNKNOWN")
            return self._answer_payload(
                query, mode, analysis, [], SearchTrace(), (time.perf_counter() - start) * 1000,
                True, flags, 0.0,
            )

        scorer = self.default_scorer
        if mode in ("greedy", "beam", "astar", "mcts"):
            if mode == "greedy":
                answer_path, trace = greedy_search(
                    self.graph, self.semantic, self.default_scorer, analysis, self.max_hops
                )
            elif mode == "beam":
                answer_path, trace = beam_search(
                    self.graph, self.semantic, self.default_scorer, analysis,
                    self.max_hops, self.beam_width,
                )
            elif mode == "astar":
                answer_path, trace = astar_search(
                    self.graph, self.semantic, self.default_scorer, analysis, self.max_hops
                )
            else:
                answer_path, trace = mcts_search(
                    self.graph, self.semantic, self.default_scorer, analysis,
                    self.max_hops, self.mcts_simulations,
                )
            ranked = [(self.default_scorer.score(answer_path, analysis), answer_path)] if answer_path else []
            score = ranked[0][0] if ranked else 0.0
            confidence = min(1.0, max(0.0, score))
            return self._answer_payload(
                query, mode, analysis, ranked, trace, (time.perf_counter() - start) * 1000,
                answer_path is None, ["NO_EVIDENCE"] if answer_path is None else [], confidence,
                scored_by=self.default_scorer,
            )

        collected = self._collect(analysis)
        union = collected["union"]
        if mode == "ensemble":
            ranked = self.default_scorer.rank(union, analysis, self.graph)
            score = ranked[0][0] if ranked else 0.0
            trace = SearchTrace(visited=len(union), expanded=len(union), note="candidate union rerank")
            return self._answer_payload(
                query, mode, analysis, ranked, trace, (time.perf_counter() - start) * 1000,
                not ranked, ["NO_EVIDENCE"] if not ranked else [], score,
                scored_by=self.default_scorer,
            )

        optimized = self.ga_scorer or self.default_scorer
        ranked = optimized.rank(union, analysis, self.graph)
        trace = SearchTrace(visited=len(union), expanded=len(union), note="GA-weighted candidate rerank")
        score = ranked[0][0] if ranked else 0.0
        confidence = self.calibrator.predict(score) if ranked else 0.0
        if mode == "ensemble_ga":
            return self._answer_payload(
                query, mode, analysis, ranked, trace, (time.perf_counter() - start) * 1000,
                not ranked, ["NO_EVIDENCE"] if not ranked else [], confidence,
                scored_by=optimized,
            )

        flags: List[str] = []
        if not ranked:
            flags.append("NO_EVIDENCE")
        elif ranked[0][1].nodes[-1] and self.graph.node_type(ranked[0][1].nodes[-1]) != analysis.target_type:
            flags.append("TYPE_MISMATCH")
        if ranked and confidence < self.calibrator.threshold:
            flags.append("LOW_CONFIDENCE")
        if ranked:
            features = optimized.features(ranked[0][1], analysis)
            if features[2] < 0.45:
                flags.append("WEAK_CONTRAST")
            if features[3] < 0.50:
                flags.append("ORDER_INCONSISTENT")
        # Even without the confidence/contrast gate, an empty evidence set must
        # lead to abstention; the ablation isolates the gate on non-empty paths.
        abstained = (not ranked) or (mode == "hybrid" and bool(flags))
        return self._answer_payload(
            query, mode, analysis, ranked, trace, (time.perf_counter() - start) * 1000,
            abstained, flags, confidence, scored_by=optimized,
        )

    @staticmethod
    def load_model(path: str | FilePath) -> Dict[str, Any]:
        model_path = FilePath(path)
        if not model_path.exists():
            return {}
        return json.loads(model_path.read_text(encoding="utf-8"))

    @classmethod
    def from_files(
        cls,
        graph_path: str | FilePath,
        model_path: Optional[str | FilePath] = None,
        **kwargs: Any,
    ) -> "ReasoningPipeline":
        graph = KnowledgeGraph.load(graph_path)
        model = cls.load_model(model_path) if model_path else {}
        calibrator = PlattCalibrator.from_dict(model["calibration"]) if "calibration" in model else None
        ga_weights = model.get("ga_weights")
        return cls(graph, calibrator=calibrator, ga_weights=ga_weights, **kwargs)
