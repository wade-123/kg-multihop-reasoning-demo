"""A small real-coded genetic algorithm for calibrating reranking weights."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple


WeightGroup = List[Tuple[List[float], bool]]


@dataclass
class GAConfig:
    population_size: int = 24
    generations: int = 18
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    mutation_sigma: float = 0.08
    tournament_size: int = 3
    elitism: int = 2
    regularization: float = 0.02
    seed: int = 42


class GeneticOptimizer:
    """Evolves feature weights using MRR plus Hit@1 on a small dev split."""

    def __init__(self, config: GAConfig | None = None, default_weights: Sequence[float] | None = None):
        self.config = config or GAConfig()
        self.default_weights = tuple(default_weights or (0.36, 0.22, 0.14, 0.16, 0.12))
        self.best_weights: Tuple[float, ...] = self.default_weights
        self.history: List[Dict[str, float]] = []

    @staticmethod
    def normalize(weights: Sequence[float]) -> Tuple[float, ...]:
        clipped = [min(1.0, max(0.0, float(value))) for value in weights]
        total = sum(clipped)
        if total <= 1e-12:
            return tuple(1.0 / len(clipped) for _ in clipped)
        return tuple(value / total for value in clipped)

    def fitness(self, weights: Sequence[float], groups: Sequence[WeightGroup]) -> float:
        normalized = self.normalize(weights)
        mrr = 0.0
        hit = 0.0
        used = 0
        for group in groups:
            if not group:
                continue
            used += 1
            ranked = sorted(
                enumerate(group),
                key=lambda item: (
                    -sum(w * x for w, x in zip(normalized, item[1][0])),
                    item[0],
                ),
            )
            first_correct_rank = None
            for rank, (_index, (_features, correct)) in enumerate(ranked, start=1):
                if correct:
                    first_correct_rank = rank
                    break
            if first_correct_rank is not None:
                mrr += 1.0 / first_correct_rank
                if first_correct_rank == 1:
                    hit += 1.0
        if used == 0:
            return 0.0
        mrr /= used
        hit /= used
        drift = sum((w - d) ** 2 for w, d in zip(normalized, self.default_weights))
        return mrr + 0.30 * hit - self.config.regularization * drift

    def _random_individual(self, rng: random.Random) -> List[float]:
        return [
            min(1.0, max(0.0, base + rng.gauss(0.0, 0.16)))
            for base in self.default_weights
        ]

    def _tournament(self, population: Sequence[List[float]], fitnesses: Sequence[float], rng: random.Random) -> List[float]:
        indices = rng.sample(range(len(population)), k=min(self.config.tournament_size, len(population)))
        best = max(indices, key=lambda idx: fitnesses[idx])
        return list(population[best])

    def fit(self, groups: Sequence[WeightGroup]) -> Tuple[float, ...]:
        rng = random.Random(self.config.seed)
        pop = [list(self.default_weights)]
        pop.extend(self._random_individual(rng) for _ in range(self.config.population_size - 1))
        self.history = []
        best_fit = -1e9
        for generation in range(self.config.generations):
            normalized_pop = [list(self.normalize(ind)) for ind in pop]
            fits = [self.fitness(ind, groups) for ind in normalized_pop]
            order = sorted(range(len(pop)), key=lambda idx: (-fits[idx], idx))
            if fits[order[0]] > best_fit:
                best_fit = fits[order[0]]
                self.best_weights = tuple(normalized_pop[order[0]])
            self.history.append(
                {
                    "generation": generation + 1,
                    "best_fitness": round(fits[order[0]], 6),
                    "mean_fitness": round(sum(fits) / len(fits), 6),
                }
            )
            next_pop: List[List[float]] = [
                list(normalized_pop[idx]) for idx in order[: self.config.elitism]
            ]
            while len(next_pop) < self.config.population_size:
                parent_a = self._tournament(normalized_pop, fits, rng)
                parent_b = self._tournament(normalized_pop, fits, rng)
                if rng.random() < self.config.crossover_rate:
                    alpha = rng.random()
                    child = [alpha * a + (1 - alpha) * b for a, b in zip(parent_a, parent_b)]
                else:
                    child = parent_a
                for i in range(len(child)):
                    if rng.random() < self.config.mutation_rate:
                        child[i] += rng.gauss(0.0, self.config.mutation_sigma)
                next_pop.append(list(self.normalize(child)))
            pop = next_pop
        return self.best_weights


def heuristic_weights_default() -> Tuple[float, ...]:
    return (0.36, 0.22, 0.14, 0.16, 0.12)
