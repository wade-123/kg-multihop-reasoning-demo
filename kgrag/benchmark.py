"""Benchmark runner and metric aggregation."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .pipeline import MODE_LABELS, ReasoningPipeline


DEFAULT_MODES = [
    "greedy",
    "beam",
    "astar",
    "mcts",
    "ensemble",
    "ensemble_ga",
    "hybrid_nogate",
    "hybrid",
]


def evaluate_query(item: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    gold = set(item.get("gold_answers", []))
    answer_id = result.get("answer_id")
    abstained = bool(result.get("abstained"))
    answerable = bool(item.get("answerable"))
    if answerable:
        correct = (not abstained) and answer_id in gold
        reciprocal_rank = 0.0
        if not abstained:
            for rank, candidate in enumerate(result.get("ranked_answers", []), start=1):
                if candidate.get("answer_id") in gold:
                    reciprocal_rank = 1.0 / rank
                    break
    else:
        correct = abstained
        reciprocal_rank = 1.0 if abstained else 0.0
    return {
        "query": item["query"],
        "pattern": item["pattern"],
        "split": item["split"],
        "answerable": answerable,
        "gold_answers": "|".join(sorted(gold)),
        "prediction_id": answer_id or "",
        "prediction": result.get("answer") or "",
        "abstained": abstained,
        "answered": not abstained,
        "correct": correct,
        "reciprocal_rank": round(reciprocal_rank, 6),
        "confidence": result.get("confidence", 0.0),
        "risk_flags": "|".join(result.get("risk_flags", [])),
        "latency_ms": result.get("latency_ms", 0.0),
        "candidate_count": len(result.get("ranked_answers", [])),
        "relations": "→".join(result.get("path", {}).get("relations", [])) if result.get("path") else "",
    }


def aggregate(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    answered = [row for row in rows if row["answered"]]
    correct_answered = [row for row in answered if row["correct"]]
    correct_answerable = [row for row in answerable if row["correct"]]
    abstained_unanswerable = [row for row in unanswerable if row["abstained"]]
    correct_unanswerable = [row for row in unanswerable if row["correct"]]
    n_answerable = max(1, len(answerable))
    n_unanswerable = max(1, len(unanswerable))
    n_answered = max(1, len(answered))
    n_total = max(1, len(rows))
    return {
        "n_total": len(rows),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit1": round(len(correct_answerable) / n_answerable, 4),
        "mrr": round(sum(row["reciprocal_rank"] for row in answerable) / n_answerable, 4),
        "answer_rate": round(sum(1 for row in answerable if row["answered"]) / n_answerable, 4),
        "unanswerable_rejection_rate": round(len(abstained_unanswerable) / n_unanswerable, 4),
        "answered_n": len(answered),
        "precision_answered": round(len(correct_answered) / n_answered, 4) if answered else 0.0,
        "hallucination_rate": round((len(answered) - len(correct_answered)) / n_answered, 4) if answered else 0.0,
        "selective_accuracy": round((len(correct_answerable) + len(correct_unanswerable)) / n_total, 4),
        "avg_latency_ms": round(sum(row["latency_ms"] for row in rows) / n_total, 4),
    }


def run_benchmark(
    pipeline: ReasoningPipeline,
    items: Sequence[Dict[str, Any]],
    modes: Sequence[str] = DEFAULT_MODES,
    output_dir: str | Path | None = None,
    split: str = "test",
) -> Dict[str, Any]:
    selected = [item for item in items if item.get("split") == split]
    rows: List[Dict[str, Any]] = []
    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in selected:
        for mode in modes:
            result = pipeline.answer(item["query"], mode)
            row = evaluate_query(item, result)
            row["mode"] = mode
            rows.append(row)
            by_mode[mode].append(row)

    metrics = {mode: aggregate(mode_rows) for mode, mode_rows in by_mode.items()}
    pattern_breakdown: Dict[str, Dict[str, Any]] = {}
    for mode, mode_rows in by_mode.items():
        patterns = sorted({row["pattern"] for row in mode_rows})
        pattern_breakdown[mode] = {}
        for pattern in patterns:
            subset = [row for row in mode_rows if row["pattern"] == pattern]
            pattern_breakdown[mode][pattern] = {
                "n": len(subset),
                "hit1": round(sum(1 for row in subset if row["answerable"] and row["correct"]) / max(1, sum(1 for row in subset if row["answerable"])), 4),
                "selective_accuracy": round(sum(1 for row in subset if row["correct"]) / max(1, len(subset)), 4),
            }

    summary = {
        "split": split,
        "n_items": len(selected),
        "mode_labels": {mode: MODE_LABELS.get(mode, mode) for mode in modes},
        "metrics": metrics,
        "pattern_breakdown": pattern_breakdown,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        csv_path = out / "benchmark_results.csv"
        fieldnames = list(rows[0].keys()) if rows else []
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        lines = [
            "# Test-set metrics",
            "",
            "| Mode | Hit@1 | MRR | Answer rate | Unanswerable rejection | Precision answered | Hallucination rate | Selective accuracy | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode in modes:
            m = metrics[mode]
            lines.append(
                f"| {MODE_LABELS.get(mode, mode)} | {m['hit1']:.3f} | {m['mrr']:.3f} | "
                f"{m['answer_rate']:.3f} | {m['unanswerable_rejection_rate']:.3f} | "
                f"{m['precision_answered']:.3f} | {m['hallucination_rate']:.3f} | "
                f"{m['selective_accuracy']:.3f} | {m['avg_latency_ms']:.2f} |"
            )
        (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary

