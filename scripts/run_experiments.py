"""Fit the small-sample calibration on dev, then evaluate once on test."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kgrag.benchmark import DEFAULT_MODES, run_benchmark  # noqa: E402
from kgrag.pipeline import ReasoningPipeline  # noqa: E402


def main() -> None:
    data = json.loads((ROOT / "data" / "benchmark.json").read_text(encoding="utf-8"))
    items = data["items"]
    dev = [item for item in items if item["split"] == "dev"]
    pipeline = ReasoningPipeline.from_files(ROOT / "data" / "kg.json")
    fit_info = pipeline.fit(dev)
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "model.json").write_text(
        json.dumps(fit_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = run_benchmark(
        pipeline,
        items,
        modes=DEFAULT_MODES,
        output_dir=results_dir,
        split="test",
    )
    print("GA weights:", [round(value, 4) for value in fit_info["ga_weights"]])
    print("Calibration:", fit_info["calibration"])
    print((results_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

