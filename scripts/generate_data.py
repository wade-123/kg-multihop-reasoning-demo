"""Generate the deterministic teaching KG and multi-hop benchmark.

Run:
    python scripts/generate_data.py

The data are synthetic and small on purpose: they make every experiment
reproducible on a laptop and expose failure modes of path-search algorithms.
They must not be read as a realistic estimate of performance on WebQSP,
ComplexWebQuestions, MetaQA or a production knowledge graph.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MAX_HOPS = 3


def build_graph() -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, str]] = []

    def add_node(node_id: str, name: str, node_type: str, description: str) -> None:
        nodes[node_id] = {"id": node_id, "name": name, "type": node_type, "description": description}

    def add_edge(source: str, relation: str, target: str, evidence: str) -> None:
        edges.append({"source": source, "relation": relation, "target": target, "evidence": evidence})

    cities = [
        ("city_gz", "广州"), ("city_sz", "深圳"), ("city_zh", "珠海"), ("city_fs", "佛山"),
        ("city_dg", "东莞"), ("city_zs", "中山"), ("city_hz", "惠州"), ("city_jm", "江门"),
    ]
    for node_id, name in cities:
        add_node(node_id, name, "city", f"{name}是粤港澳大湾区的一座城市")

    fields = [
        ("field_kg", "知识图谱", "实体关系抽取、知识表示与多跳推理"),
        ("field_nlp", "自然语言处理", "机器翻译、语义理解与信息抽取"),
        ("field_cv", "计算机视觉", "图像识别、目标检测与视频理解"),
        ("field_sec", "网络安全", "入侵检测、流量分析与隐私保护"),
        ("field_se", "软件工程", "缺陷预测、程序修复与软件测试"),
        ("field_ml", "机器学习", "小样本学习、联邦学习与元学习"),
        ("field_dm", "数据挖掘", "聚类分析、推荐系统与图数据挖掘"),
    ]
    for node_id, name, desc in fields:
        add_node(node_id, name, "field", f"{name}方向关注{desc}")

    institutions = [
        ("inst_zn", "华南智能研究院", "city_gz", "位于广州的智能技术研究机构"),
        ("inst_ln", "岭南数据科学实验室", "city_gz", "位于广州的数据科学实验室"),
        ("inst_sz", "深圳视觉计算中心", "city_sz", "位于深圳的视觉计算研究机构"),
        ("inst_pc", "鹏城网络空间研究院", "city_sz", "位于深圳的网络空间安全研究院"),
        ("inst_zh", "珠海软件工程研究所", "city_zh", "位于珠海的软件工程研究所"),
        ("inst_fs", "佛山智能制造学院", "city_fs", "位于佛山的智能制造学院"),
        ("inst_dg", "东莞大数据实验室", "city_dg", "位于东莞的大数据实验室"),
        ("inst_zs", "中山语言计算中心", "city_zs", "位于中山的语言计算研究中心"),
    ]
    for node_id, name, city_id, desc in institutions:
        add_node(node_id, name, "institution", desc)
        add_edge(node_id, "位于", city_id, f"{name}位于{city_name(cities, city_id)}")

    awards = [
        ("award_ny", "南粤青年科技奖"), ("award_ln", "岭南优秀论文奖"), ("award_zj", "珠江技术创新奖"),
        ("award_sc", "穗城人工智能奖"), ("award_gd", "广东软件工程奖"), ("award_yc", "羊城数据科学奖"),
    ]
    for node_id, name in awards:
        add_node(node_id, name, "award", f"{name}是面向科研人员的学术奖励")

    venues = [
        ("venue_ai", "中国人工智能大会", "inst_zn", "人工智能领域的学术会议"),
        ("venue_nlp", "语言处理前沿会议", "inst_zs", "自然语言处理领域的学术会议"),
        ("venue_vision", "视觉计算学报", "inst_sz", "计算机视觉领域的学术期刊"),
        ("venue_sec", "网络安全实践研讨会", "inst_pc", "网络安全领域的学术会议"),
        ("venue_se", "软件工程案例大会", "inst_zh", "软件工程领域的学术会议"),
        ("venue_ml", "机器学习前沿论坛", "inst_fs", "机器学习领域的学术论坛"),
        ("venue_dm", "数据智能论坛", "inst_ln", "数据挖掘领域的学术论坛"),
        ("venue_data", "数据挖掘进展会议", "inst_dg", "数据挖掘与大数据领域的会议"),
    ]
    for node_id, name, host_id, desc in venues:
        add_node(node_id, name, "venue", desc)
        add_edge(node_id, "主办方", host_id, f"{name}的主办方是{node_name(institutions, host_id, 'institution')}")

    person_specs = [
        ("p_zhangwei", "张伟", "inst_zn", "field_kg", "award_ny", None, "知识图谱与多跳推理"),
        ("p_lina", "李娜", "inst_ln", "field_dm", "award_yc", None, "数据挖掘与推荐系统"),
        ("p_wangqiang", "王强", "inst_sz", "field_cv", "award_sc", None, "计算机视觉与视频理解"),
        ("p_liuyang", "刘洋", "inst_pc", "field_sec", "award_gd", None, "网络安全与入侵检测"),
        ("p_chenjing", "陈静", "inst_ln", "field_nlp", "award_ln", "p_zhangwei", "神经机器翻译与语义理解"),
        ("p_zhaolei", "赵磊", "inst_zn", "field_kg", "award_zj", "p_zhangwei", "知识图谱问答与关系抽取"),
        ("p_sunyue", "孙悦", "inst_dg", "field_dm", "award_ln", "p_lina", "推荐系统与图数据挖掘"),
        ("p_zhouhang", "周航", "inst_ln", "field_ml", "award_yc", "p_lina", "小样本学习与联邦学习"),
        ("p_wuting", "吴婷", "inst_sz", "field_cv", "award_ny", "p_wangqiang", "动作识别与多模态理解"),
        ("p_zhengkai", "郑凯", "inst_zh", "field_se", "award_zj", "p_wangqiang", "软件缺陷预测与程序修复"),
        ("p_fengxue", "冯雪", "inst_pc", "field_sec", "award_gd", "p_liuyang", "加密流量分析与隐私计算"),
        ("p_hejun", "何俊", "inst_zs", "field_nlp", "award_sc", "p_liuyang", "对话理解与多语言信息抽取"),
    ]
    person_names = {node_id: name for node_id, name, *_ in person_specs}
    for node_id, name, inst_id, field_id, award_id, advisor, desc in person_specs:
        add_node(node_id, name, "person", f"{name}是研究{desc}的学者")
        add_edge(node_id, "就职于", inst_id, f"{name}就职于{node_name(institutions, inst_id, 'institution')}")
        add_edge(node_id, "研究领域", field_id, f"{name}的研究领域是{node_name(fields, field_id, 'field')}")
        add_edge(node_id, "获得奖项", award_id, f"{name}获得了{node_name(awards, award_id, 'award')}")
        if advisor:
            add_edge(node_id, "导师", advisor, f"{name}的导师是{person_names[advisor]}")

    coauthor_pairs = [
        ("p_zhangwei", "p_chenjing"), ("p_zhangwei", "p_zhaolei"), ("p_zhangwei", "p_lina"),
        ("p_lina", "p_sunyue"), ("p_lina", "p_zhouhang"), ("p_lina", "p_wangqiang"),
        ("p_wangqiang", "p_wuting"), ("p_wangqiang", "p_zhengkai"), ("p_wangqiang", "p_zhangwei"),
        ("p_liuyang", "p_fengxue"), ("p_liuyang", "p_hejun"), ("p_liuyang", "p_lina"),
        ("p_chenjing", "p_hejun"), ("p_zhaolei", "p_zhouhang"), ("p_sunyue", "p_wuting"),
        ("p_fengxue", "p_zhengkai"), ("p_zhouhang", "p_chenjing"),
    ]
    for left, right in coauthor_pairs:
        add_edge(left, "合作关系", right, f"{person_names[left]}与{person_names[right]}合作发表论文")
        add_edge(right, "合作关系", left, f"{person_names[right]}与{person_names[left]}合作发表论文")

    field_to_venues = {
        "field_kg": ["venue_ai"],
        "field_nlp": ["venue_nlp"],
        "field_cv": ["venue_vision"],
        "field_sec": ["venue_sec"],
        "field_se": ["venue_se"],
        "field_ml": ["venue_ml"],
        "field_dm": ["venue_dm", "venue_data"],
    }
    paper_cores = {
        "p_zhangwei": ("知识图谱多跳推理", "时序知识图谱补全"),
        "p_lina": ("高维数据聚类", "可解释数据挖掘"),
        "p_wangqiang": ("细粒度视觉识别", "跨域目标检测"),
        "p_liuyang": ("入侵检测与响应", "软件供应链安全"),
        "p_chenjing": ("低资源神经机器翻译", "语义角色标注"),
        "p_zhaolei": ("知识图谱问答", "实体关系抽取"),
        "p_sunyue": ("推荐系统去偏", "图数据挖掘"),
        "p_zhouhang": ("小样本元学习", "联邦机器学习"),
        "p_wuting": ("视频动作识别", "多模态视觉理解"),
        "p_zhengkai": ("软件缺陷预测", "程序自动修复"),
        "p_fengxue": ("加密流量分析", "隐私保护计算"),
        "p_hejun": ("对话语义理解", "多语言信息抽取"),
    }
    for person_id, name, _inst, field_id, _award, _advisor, _desc in person_specs:
        field_name = node_name(fields, field_id, "field")
        core_one, core_two = paper_cores[person_id]
        titles = [
            f"基于{core_one}的{field_name}方法",
            f"面向{core_two}的{field_name}研究",
        ]
        venue_ids = field_to_venues[field_id]
        for index, title in enumerate(titles):
            paper_id = f"paper_{person_id}_{index + 1}"
            add_node(paper_id, title, "paper", f"{name}撰写的关于{title.replace('研究', '')}的论文")
            add_edge(person_id, "发表论文", paper_id, f"{name}发表了论文《{title}》")
            add_edge(paper_id, "论文主题", field_id, f"论文《{title}》的主题属于{field_name}")
            venue_id = venue_ids[index % len(venue_ids)]
            add_edge(paper_id, "发表于", venue_id, f"论文《{title}》发表于{node_name(venues, venue_id, 'venue')}")

    return list(nodes.values()), edges


def city_name(cities: Sequence[Tuple[str, str]], node_id: str) -> str:
    return dict(cities)[node_id]


def node_name(items: Sequence[Tuple[Any, ...]], node_id: str, kind: str) -> str:
    for item in items:
        if item[0] == node_id:
            return str(item[1])
    raise KeyError((node_id, kind))


def paths_for_chain(edges: Sequence[Dict[str, str]], start: str, relation_chain: Sequence[str]) -> List[List[str]]:
    states: List[Tuple[str, List[str]]] = [(start, [start])]
    for relation in relation_chain:
        next_states: List[Tuple[str, List[str]]] = []
        for node, path in states:
            for edge in edges:
                if edge["source"] == node and edge["relation"] == relation and edge["target"] not in path:
                    next_states.append((edge["target"], path + [edge["target"]]))
        states = next_states
        if not states:
            break
    return [path for _, path in states]


def build_queries(
    nodes: Sequence[Dict[str, Any]],
    edges: Sequence[Dict[str, str]],
) -> List[Dict[str, Any]]:
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for node in nodes:
        by_type.setdefault(node["type"], []).append(node)
    rng = random.Random(20261228)

    patterns: List[Tuple[str, str, str, List[str]]] = [
        ("A", "person", "city", ["就职于", "位于"]),
        ("B", "person", "institution", ["导师", "就职于"]),
        ("C", "person", "venue", ["发表论文", "发表于"]),
        ("D", "person", "field", ["发表论文", "论文主题"]),
        ("E", "person", "award", ["合作关系", "获得奖项"]),
        ("F", "person", "field", ["合作关系", "研究领域"]),
        ("G", "person", "institution", ["合作关系", "就职于"]),
        ("H", "person", "award", ["导师", "获得奖项"]),
        ("I", "paper", "field", ["论文主题"]),
        ("J", "paper", "venue", ["发表于"]),
        ("J2", "paper", "institution", ["发表于", "主办方"]),
        ("K", "venue", "city", ["主办方", "位于"]),
        ("L", "person", "field", ["导师", "研究领域"]),
        ("M", "person", "paper", ["合作关系", "发表论文"]),
        ("N", "person", "award", ["获得奖项"]),
        ("O", "person", "field", ["研究领域"]),
        ("P", "venue", "institution", ["主办方"]),
        ("Q", "person", "institution", ["导师", "合作关系", "就职于"]),
    ]
    templates = {
        "A": "{anchor}就职于哪个机构，该机构位于哪个城市？",
        "B": "{anchor}的导师就职于哪个机构？",
        "C": "{anchor}发表的论文发表于哪个会议或期刊？",
        "D": "{anchor}发表的论文主要研究什么主题？",
        "E": "与{anchor}合作过的学者获得了什么奖项？",
        "F": "与{anchor}合作过的学者研究什么领域？",
        "G": "与{anchor}合作过的学者就职于哪个机构？",
        "H": "{anchor}的导师获得了什么奖项？",
        "I": "论文《{anchor}》的主题是什么？",
        "J": "论文《{anchor}》发表于哪个会议或期刊？",
        "J2": "论文《{anchor}》发表于的会议主办方是哪个机构？",
        "K": "{anchor}的主办机构位于哪个城市？",
        "L": "{anchor}的导师研究什么领域？",
        "M": "与{anchor}合作过的学者发表了哪篇论文？",
        "N": "{anchor}获得了什么奖项？",
        "O": "{anchor}研究什么领域？",
        "P": "{anchor}的主办机构是哪个？",
        "Q": "{anchor}的导师的合作者就职于哪个机构？",
    }

    pools: Dict[str, List[Dict[str, Any]]] = {}
    for code, start_type, target_type, chain in patterns:
        pool: List[Dict[str, Any]] = []
        for node in by_type.get(start_type, []):
            paths = paths_for_chain(edges, node["id"], chain)
            if not paths:
                continue
            gold_answers = sorted({path[-1] for path in paths})
            query = templates[code].format(anchor=node["name"])
            pool.append(
                {
                    "id": f"q_{code}_{node['id']}",
                    "query": query,
                    "pattern": code,
                    "anchor_id": node["id"],
                    "anchor_name": node["name"],
                    "target_type": target_type,
                    "gold_relations": chain,
                    "gold_answers": gold_answers,
                    "gold_paths": paths,
                    "answerable": True,
                }
            )
        pools[code] = pool

    # Round-robin sampling keeps every reasoning pattern represented.
    answerable: List[Dict[str, Any]] = []
    codes = [pattern[0] for pattern in patterns]
    indices = {code: 0 for code in codes}
    while len(answerable) < 120:
        progressed = False
        for code in codes:
            if len(answerable) >= 120:
                break
            pool = pools[code]
            if indices[code] < len(pool):
                answerable.append(pool[indices[code]])
                indices[code] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(answerable)
    for index, item in enumerate(answerable):
        item["id"] = f"ans_{index + 1:03d}_{item['pattern']}"
        item["split"] = "dev" if index < 24 else "test"

    unanswerable: List[Dict[str, Any]] = []
    for node in by_type["award"][:6]:
        unanswerable.append(
            {
                "id": "",
                "query": f"{node['name']}位于哪个城市？",
                "pattern": "U_no_path_award",
                "anchor_id": node["id"],
                "anchor_name": node["name"],
                "target_type": "city",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    for node in by_type["field"][:6]:
        unanswerable.append(
            {
                "id": "",
                "query": f"研究{node['name']}的导师是谁？",
                "pattern": "U_no_path_field",
                "anchor_id": node["id"],
                "anchor_name": node["name"],
                "target_type": "person",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    for node in by_type["venue"][:6]:
        unanswerable.append(
            {
                "id": "",
                "query": f"{node['name']}获得了什么奖项？",
                "pattern": "U_type_mismatch",
                "anchor_id": node["id"],
                "anchor_name": node["name"],
                "target_type": "award",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    ghost_names = ["李明", "黄磊", "林峰", "许晴", "谢楠", "高远"]
    for name in ghost_names:
        unanswerable.append(
            {
                "id": "",
                "query": f"{name}就职于哪个机构，该机构位于哪个城市？",
                "pattern": "U_missing_entity",
                "anchor_id": "",
                "anchor_name": name,
                "target_type": "city",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    # Hard unanswerable cases: the target type is reachable, but the graph
    # lacks the relation demanded by the question. A search-only baseline is
    # tempted to return the nearest typed entity; the risk gate should abstain.
    for node in by_type["person"][:6]:
        unanswerable.append(
            {
                "id": "",
                "query": f"{node['name']}获得的奖励位于哪个城市？",
                "pattern": "U_hard_reward_city",
                "anchor_id": node["id"],
                "anchor_name": node["name"],
                "target_type": "city",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    for node in by_type["paper"][:6]:
        unanswerable.append(
            {
                "id": "",
                "query": f"论文《{node['name']}》的作者就职于哪个机构？",
                "pattern": "U_hard_missing_author_edge",
                "anchor_id": node["id"],
                "anchor_name": node["name"],
                "target_type": "institution",
                "gold_relations": [],
                "gold_answers": [],
                "gold_paths": [],
                "answerable": False,
            }
        )
    rng.shuffle(unanswerable)
    for index, item in enumerate(unanswerable):
        item["id"] = f"unans_{index + 1:02d}"
        item["split"] = "dev" if index < 4 else "test"

    return answerable + unanswerable


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    nodes, edges = build_graph()
    queries = build_queries(nodes, edges)
    graph_payload = {
        "meta": {
            "name": "粤港澳大湾区科研合作教学图谱",
            "synthetic": True,
            "description": "Deterministic tiny KG for reproducible multi-hop reasoning demos.",
        },
        "nodes": nodes,
        "edges": edges,
    }
    train = [item for item in queries if item["split"] == "dev"]
    test = [item for item in queries if item["split"] == "test"]
    benchmark_payload = {
        "meta": {
            "name": "KG-MultiHop-Mini v1",
            "synthetic": True,
            "max_hops": MAX_HOPS,
            "seed": 20261228,
            "dev_size": len(train),
            "test_size": len(test),
            "note": "Tiny synthetic benchmark for course prototype; not a substitute for public KGQA benchmarks.",
        },
        "items": queries,
    }
    (DATA_DIR / "kg.json").write_text(
        json.dumps(graph_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DATA_DIR / "benchmark.json").write_text(
        json.dumps(benchmark_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats = {
        "nodes": len(nodes),
        "edges": len(edges),
        "dev": len(train),
        "test": len(test),
        "answerable": sum(1 for item in queries if item["answerable"]),
        "unanswerable": sum(1 for item in queries if not item["answerable"]),
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
