"""Small-sample Platt calibration and a precision-oriented abstention threshold."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, List, Sequence, Tuple

from .semantic import sigmoid


@dataclass
class CalibrationReport:
    a: float
    b: float
    threshold: float
    dev_size: int
    min_precision: float
    dev_coverage: float
    dev_precision: float


class PlattCalibrator:
    def __init__(self, a: float = 4.0, b: float = -2.0, threshold: float = 0.5):
        self.a = float(a)
        self.b = float(b)
        self.threshold = float(threshold)
        self.report: CalibrationReport | None = None

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "PlattCalibrator":
        if not scores or len(scores) != len(labels):
            self.a, self.b, self.threshold = 4.0, -2.0, 0.5
            return self
        n = len(scores)
        mean = sum(scores) / n
        variance = sum((x - mean) ** 2 for x in scores) / n
        std = math.sqrt(variance) if variance > 1e-9 else 1.0
        normalized = [(x - mean) / std for x in scores]
        a, b = 1.0, 0.0
        learning_rate = 0.25
        l2 = 1e-3
        for _ in range(600):
            grad_a = 0.0
            grad_b = 0.0
            for x, y in zip(normalized, labels):
                pred = sigmoid(a * x + b)
                grad_a += (pred - y) * x
                grad_b += pred - y
            grad_a = grad_a / n + l2 * a
            grad_b = grad_b / n
            a -= learning_rate * grad_a
            b -= learning_rate * grad_b
        self._mean = mean
        self._std = std
        self.a, self.b = a, b
        probs = [self.predict(score) for score in scores]
        threshold, coverage, precision = self.select_threshold(probs, labels)
        self.threshold = threshold
        self.report = CalibrationReport(
            a=a,
            b=b,
            threshold=threshold,
            dev_size=n,
            min_precision=0.90,
            dev_coverage=coverage,
            dev_precision=precision,
        )
        return self

    def _raw(self, score: float) -> float:
        mean = getattr(self, "_mean", 0.0)
        std = getattr(self, "_std", 1.0)
        return self.a * ((score - mean) / std) + self.b

    def predict(self, score: float) -> float:
        return sigmoid(self._raw(score))

    @staticmethod
    def select_threshold(probs: Sequence[float], labels: Sequence[int], min_precision: float = 0.90) -> Tuple[float, float, float]:
        if not probs:
            return 0.5, 0.0, 0.0
        # 0.5 is the natural calibrated decision boundary; do not let a tiny
        # dev split lower it to zero merely because every dev answer is right.
        candidates = sorted({prob for prob in probs if prob >= 0.5} | {0.5, 1.0})
        best = (1.01, 0.0, 0.0)
        for threshold in candidates:
            answered = [label for prob, label in zip(probs, labels) if prob >= threshold]
            if not answered:
                continue
            precision = sum(answered) / len(answered)
            coverage = len(answered) / len(probs)
            if precision >= min_precision:
                if coverage > best[1] or (coverage == best[1] and threshold < best[0]):
                    best = (float(threshold), coverage, precision)
        if best[0] > 1.0:
            # If no threshold reaches the target precision on this tiny dev set,
            # use a conservative threshold that answers only the highest score.
            highest = max(probs)
            answered = [label for prob, label in zip(probs, labels) if prob >= highest]
            return highest, len(answered) / len(probs), sum(answered) / len(answered)
        return best

    def to_dict(self, mean: float | None = None, std: float | None = None) -> dict:
        payload = {
            "a": self.a,
            "b": self.b,
            "threshold": self.threshold,
            "mean": getattr(self, "_mean", mean if mean is not None else 0.0),
            "std": getattr(self, "_std", std if std is not None else 1.0),
        }
        if self.report is not None:
            payload["report"] = self.report.__dict__
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "PlattCalibrator":
        instance = cls(
            a=payload.get("a", 4.0),
            b=payload.get("b", -2.0),
            threshold=payload.get("threshold", 0.5),
        )
        instance._mean = float(payload.get("mean", 0.0))
        instance._std = float(payload.get("std", 1.0)) or 1.0
        if "report" in payload:
            instance.report = CalibrationReport(**payload["report"])
        return instance
