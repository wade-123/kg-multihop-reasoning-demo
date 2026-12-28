"""Query understanding and a deterministic offline semantic proxy.

The prototype deliberately keeps the semantic layer replaceable.  The default
mode uses TF-IDF character n-grams, which needs no model download and makes the
benchmark exactly reproducible.  A real LLM can be plugged in through the
OpenAI-compatible reranker documented in README.md; it is not needed to run.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .graph import KnowledgeGraph


RELATION_DESCRIPTIONS: Dict[str, str] = {
    "导师": "导师 师从 学术指导 某人的导师是哪位学者",
    "就职于": "就职 工作单位 任职 学者所在的机构 实验室 大学",
    "位于": "位于 地理位置 机构所在的城市 在哪里",
    "研究领域": "研究领域 研究方向 学者从事的学科方向",
    "发表论文": "发表论文 撰写 作者的论文 成果",
    "论文主题": "论文主题 研究主题 论文所属的领域方向",
    "发表于": "发表于 发表渠道 刊登 会议 期刊",
    "主办方": "主办方 主办机构 会议或期刊的主办单位",
    "合作关系": "合作关系 合作者 共同发表论文 科研合作 学者",
    "获得奖项": "获得奖项 荣誉 奖励 学者获得的奖项",
}

# Short cue words used by the order-consistency feature.  A path whose
# relations appear in the same order as their cues in the question is more
# plausible than an order-swapped path with an identical bag of relations.
RELATION_CUES: Dict[str, Tuple[str, ...]] = {
    "导师": ("导师", "师从"),
    "就职于": ("就职", "任职", "工作单位", "所在机构"),
    "位于": ("位于", "城市", "哪里"),
    "研究领域": ("研究领域", "研究方向", "从事", "研究什么", "领域"),
    "发表论文": ("发表的论文", "发表论文", "撰写", "发表了", "发表"),
    "论文主题": ("论文主题", "主题", "研究什么"),
    "发表于": ("发表于", "刊登", "发表"),
    "主办方": ("主办方", "主办"),
    "合作关系": ("合作",),
    "获得奖项": ("获得", "奖项", "什么奖"),
}

TYPE_KEYWORDS = {
    "person": ("哪位学者", "哪个人", "是谁", "谁"),
    "institution": ("哪个机构", "哪所机构", "哪个大学", "哪所大学", "哪个实验室", "哪个研究中心", "主办方", "单位"),
    "city": ("哪个城市", "哪座城市", "哪个地方", "哪里", "城市"),
    "venue": ("哪个会议", "哪个期刊", "什么会议", "什么期刊", "会议或期刊", "会议", "期刊"),
    "paper": ("哪篇论文", "什么论文", "哪篇"),
    "field": ("什么领域", "哪个领域", "什么主题", "什么方向", "研究领域", "主题", "领域"),
    "award": ("什么奖项", "哪个奖项", "什么奖", "哪个奖", "荣誉"),
}

TYPE_DESCRIPTIONS = {
    "person": "学者 人物 作者",
    "institution": "机构 大学 实验室 研究中心 研究院 主办方",
    "city": "城市 地理位置",
    "venue": "会议 期刊 发表渠道",
    "paper": "论文 文章",
    "field": "领域 主题 研究方向",
    "award": "奖项 荣誉 奖励",
}

STOPWORDS = (
    "请问", "请", "一下", "是什么", "哪个", "哪些", "什么", "哪里", "谁", "的", "了", "吗", "呢",
    "是", "在", "和", "与", "及", "或", "由", "把", "被",
)


def tokenize(text: str) -> List[str]:
    """Character unigrams and bigrams work reasonably for short Chinese text."""
    text = re.sub(r"[\s，。？！、；：,.?!;:（）()《》<>“”\"'·\-—…]+", "", text.lower())
    if not text:
        return []
    tokens = list(text)
    tokens.extend(text[i : i + 2] for i in range(max(0, len(text) - 1)))
    return tokens


@dataclass
class QueryAnalysis:
    query: str
    anchors: List[str]
    target_type: Optional[str]
    query_core: str


class SemanticProxy:
    """TF-IDF semantic similarity over relation descriptions and node text."""

    def __init__(self, graph: KnowledgeGraph):
        self.graph = graph
        self.relation_names = sorted({edge.relation for edge in graph.edges} | set(RELATION_DESCRIPTIONS))
        self._doc_tokens: Dict[str, Counter[str]] = {}
        for relation in self.relation_names:
            desc = f"{relation} {RELATION_DESCRIPTIONS.get(relation, '')}"
            self._doc_tokens[relation] = Counter(tokenize(desc))
        self._idf: Dict[str, float] = {}
        docs = list(self._doc_tokens.values())
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        n_docs = max(1, len(docs))
        for token, count in df.items():
            self._idf[token] = math.log((1 + n_docs) / (1 + count)) + 1.0
        self._relation_vectors = {
            rel: self._vector_from_counter(counter) for rel, counter in self._doc_tokens.items()
        }

    @staticmethod
    def _normalize(vectors: Dict[str, float]) -> Dict[str, float]:
        norm = math.sqrt(sum(value * value for value in vectors.values()))
        if norm == 0:
            return {}
        return {key: value / norm for key, value in vectors.items()}

    def _vector_from_counter(self, counter: Counter[str]) -> Dict[str, float]:
        weighted = {
            token: (1.0 + math.log(count)) * self._idf.get(token, 1.0)
            for token, count in counter.items()
        }
        return self._normalize(weighted)

    def vector(self, text: str) -> Dict[str, float]:
        return self._vector_from_counter(Counter(tokenize(text)))

    @staticmethod
    def cosine(left: Dict[str, float], right: Dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(key, 0.0) for key, value in left.items())

    def similarity(self, text_a: str, text_b: str) -> float:
        return max(0.0, min(1.0, self.cosine(self.vector(text_a), self.vector(text_b))))

    def relation_similarity(self, relation: str, query_core: str) -> float:
        rel_vec = self._relation_vectors.get(relation)
        if rel_vec is None:
            rel_vec = self.vector(f"{relation} {RELATION_DESCRIPTIONS.get(relation, '')}")
        return max(0.0, min(1.0, self.cosine(rel_vec, self.vector(query_core))))

    def path_similarity(self, relations: Sequence[str], query_core: str) -> float:
        description = " ".join(
            f"{relation} {RELATION_DESCRIPTIONS.get(relation, '')}" for relation in relations
        )
        return self.similarity(description, query_core)

    def coverage(self, relations: Sequence[str], query_core: str) -> float:
        """Fraction of relation cues whose name or description overlaps the query."""
        if not relations:
            return 0.0
        query_tokens = set(tokenize(query_core))
        hits = 0
        for relation in relations:
            tokens = set(tokenize(f"{relation} {RELATION_DESCRIPTIONS.get(relation, '')}"))
            if tokens & query_tokens:
                hits += 1
        return hits / len(relations)

    def order_consistency(self, relations: Sequence[str], query_core: str) -> float:
        """How well relation order matches cue order in the question."""
        if not relations:
            return 0.0
        text = query_core.replace(" ", "")
        positions: List[int] = []
        for relation in relations:
            # Prefer the longest (most specific) cue.  Otherwise a generic
            # substring such as "发表" would mask the position of "发表于".
            cues = sorted(RELATION_CUES.get(relation, (relation,)), key=len, reverse=True)
            chosen = None
            for cue in cues:
                position = text.find(cue)
                if position >= 0:
                    chosen = position
                    break
            if chosen is None:
                return 0.0
            positions.append(chosen)
        if len(positions) == 1:
            return 1.0
        good_pairs = sum(
            1 for left, right in zip(positions, positions[1:]) if right >= left
        )
        return good_pairs / (len(positions) - 1)

    def node_similarity(self, node_id: str, query_core: str) -> float:
        node = self.graph.nodes[node_id]
        text = f"{node.get('name', '')} {node.get('description', '')} {TYPE_DESCRIPTIONS.get(str(node['type']), '')}"
        return self.similarity(text, query_core)

    def infer_target_type(self, query: str) -> Optional[str]:
        # Check more specific patterns first.
        if any(word in query for word in ("奖项", "什么奖", "哪个奖", "荣誉")):
            return "award"
        if any(word in query for word in ("城市", "哪里")):
            return "city"
        # "会议主办方是哪个机构" asks for an institution, so institution
        # keywords must be checked before the generic "会议/期刊" cue.
        if any(word in query for word in ("机构", "大学", "实验室", "研究中心", "研究院", "主办方", "单位")):
            return "institution"
        if any(word in query for word in ("会议", "期刊")):
            return "venue"
        if any(word in query for word in ("主题", "领域", "研究方向")):
            return "field"
        if any(word in query for word in ("哪篇论文", "什么论文")):
            return "paper"
        if any(word in query for word in ("哪位", "哪个人", "是谁", "谁")):
            return "person"
        return None

    def find_anchors(self, query: str) -> List[str]:
        hits: List[Tuple[int, str]] = []
        for node_id, node in self.graph.nodes.items():
            name = str(node["name"])
            if name and name in query:
                hits.append((len(name), node_id))
        hits.sort(reverse=True)
        anchors: List[str] = []
        occupied = ""
        for _, node_id in hits:
            name = self.graph.name(node_id)
            if name in occupied:
                continue
            anchors.append(node_id)
            occupied += name
        return anchors[:3]

    def query_core(self, query: str, anchors: Iterable[str]) -> str:
        core = query
        for node_id in sorted(anchors, key=lambda item: len(self.graph.name(item)), reverse=True):
            core = core.replace(self.graph.name(node_id), " ")
        for word in STOPWORDS:
            core = core.replace(word, " ")
        return core.strip()

    def analyze(self, query: str) -> QueryAnalysis:
        anchors = self.find_anchors(query)
        return QueryAnalysis(
            query=query,
            anchors=anchors,
            target_type=self.infer_target_type(query),
            query_core=self.query_core(query, anchors),
        )


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)
