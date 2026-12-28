from pathlib import Path
import unittest

from kgrag.benchmark import aggregate
from kgrag.pipeline import ReasoningPipeline


ROOT = Path(__file__).resolve().parents[1]


class KGReasoningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = ReasoningPipeline.from_files(
            ROOT / "data" / "kg.json",
            ROOT / "results" / "model.json",
        )

    def test_graph_is_loaded(self):
        stats = self.pipeline.graph.stats()
        self.assertEqual(stats["nodes"], 73)
        self.assertEqual(stats["edges"], 166)
        self.assertIn("person", stats["types"])
        self.assertIn("合作关系", stats["relations"])

    def test_two_hop_question_is_answered(self):
        result = self.pipeline.answer("陈静的导师获得了什么奖项？", "hybrid")
        self.assertFalse(result["abstained"])
        self.assertEqual(result["answer"], "南粤青年科技奖")
        self.assertEqual(result["path"]["relations"], ["导师", "获得奖项"])
        self.assertGreater(result["confidence"], 0.5)

    def test_three_hop_question_is_answered(self):
        result = self.pipeline.answer("吴婷的导师的合作者就职于哪个机构？", "hybrid")
        self.assertFalse(result["abstained"])
        self.assertEqual(result["path"]["relations"], ["导师", "合作关系", "就职于"])
        self.assertIn(result["answer"], {"岭南数据科学实验室", "珠海软件工程研究所", "华南智能研究院"})

    def test_missing_entity_abstains(self):
        result = self.pipeline.answer("李明就职于哪个机构，该机构位于哪个城市？", "hybrid")
        self.assertTrue(result["abstained"])
        self.assertIn("ENTITY_NOT_LINKED", result["risk_flags"])

    def test_relation_mismatch_is_rejected_by_gate(self):
        query = "张伟获得的奖励位于哪个城市？"
        ungated = self.pipeline.answer(query, "hybrid_nogate")
        gated = self.pipeline.answer(query, "hybrid")
        self.assertFalse(ungated["abstained"])
        self.assertTrue(gated["abstained"])
        self.assertIn("ORDER_INCONSISTENT", gated["risk_flags"])

    def test_modes_return_structured_payload(self):
        for mode in ("greedy", "beam", "astar", "mcts", "ensemble", "ensemble_ga", "hybrid_nogate", "hybrid"):
            result = self.pipeline.answer("张伟研究什么领域？", mode)
            self.assertEqual(result["mode"], mode)
            self.assertIn("abstained", result)
            self.assertIn("confidence", result)

    def test_aggregate_metric_boundaries(self):
        rows = [
            {"answerable": True, "answered": True, "correct": True, "abstained": False, "reciprocal_rank": 1.0, "latency_ms": 1.0},
            {"answerable": True, "answered": True, "correct": False, "abstained": False, "reciprocal_rank": 0.0, "latency_ms": 1.0},
            {"answerable": False, "answered": False, "correct": True, "abstained": True, "reciprocal_rank": 1.0, "latency_ms": 1.0},
        ]
        metrics = aggregate(rows)
        self.assertEqual(metrics["hit1"], 0.5)
        self.assertEqual(metrics["unanswerable_rejection_rate"], 1.0)
        self.assertEqual(metrics["hallucination_rate"], 0.5)
        self.assertEqual(metrics["selective_accuracy"], round(2 / 3, 4))


if __name__ == "__main__":
    unittest.main()

