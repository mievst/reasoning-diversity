"""Подсчёт метрик по сэмплам прогона: пер-задачная таблица + сводка."""

import logging

import numpy as np
import pandas as pd

from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.records import ProblemSamples

log = logging.getLogger(__name__)


def available_artifacts(records: list[ProblemSamples]) -> set[str]:
    """Какие артефакты есть в прогоне (см. ``ProblemMetric.requires``)."""
    completions = [c for r in records for c in r.completions]
    available = set()
    if any(c.mean_nll is not None for c in completions):
        available.add("logprobs")
    if records and all(r.greedy is not None for r in records):
        available.add("greedy")
    if any(c.steps is not None for c in completions):
        available.add("steps")
    return available


def _uses_weights(metric: ProblemMetric) -> bool:
    return type(metric).weight is not ProblemMetric.weight


def weighted_nanmean(values: np.ndarray, weights: np.ndarray) -> float | None:
    """Взвешенное среднее по задачам, где метрика определена; None, если таких нет."""
    mask = ~np.isnan(values) & (weights > 0)
    if not mask.any():
        return None
    return float(np.sum(values[mask] * weights[mask]) / np.sum(weights[mask]))


class Evaluator:
    """Считает набор метрик по задачам и сводит их по прогону."""

    def __init__(self, metrics: list[ProblemMetric]) -> None:
        """Задать метрики (их собирает Hydra из configs/metrics)."""
        names = [m.name for m in metrics]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"повторяются имена метрик: {sorted(duplicates)}")
        self.metrics = metrics

    def evaluate(self, records: list[ProblemSamples]) -> tuple[pd.DataFrame, dict]:
        """Посчитать метрики.

        Метрики, которым не хватает артефактов прогона (``requirements``), пропускаются
        с предупреждением.

        Returns:
            Пер-задачная таблица (строка — задача; для взвешенных метрик ещё колонка
            ``<имя>__weight``) и сводка для results.json.
        """
        available = available_artifacts(records)
        active = []
        for metric in self.metrics:
            missing = metric.requirements() - available
            if missing:
                log.warning("Метрика %s пропущена: нет %s", metric.name, ", ".join(sorted(missing)))
            else:
                active.append(metric)

        rows = []
        for record in records:
            row: dict = {
                "problem_id": record.problem.id,
                "num_samples": len(record.completions),
                "num_correct": record.num_correct,
                # Для парного разбора: RL обычно меняет и длину ответов, и долю обрезанных
                "mean_num_tokens": float(np.mean([c.num_tokens for c in record.completions])),
                "truncated_frac": float(
                    np.mean([c.finish_reason == "length" for c in record.completions])
                ),
            }
            if record.greedy is not None:
                row["greedy_correct"] = record.greedy.correct
            for metric in active:
                row[metric.name] = metric(record)
                if _uses_weights(metric):
                    row[f"{metric.name}__weight"] = metric.weight(record)
            rows.append(row)
        table = pd.DataFrame(rows)

        metrics = {}
        for metric in active:
            values = table[metric.name].to_numpy(dtype=float)
            weights = (
                table[f"{metric.name}__weight"].to_numpy(dtype=float)
                if _uses_weights(metric)
                else np.ones(len(table))
            )
            metrics[metric.name] = weighted_nanmean(values, weights)

        completions = [c for r in records for c in r.completions]
        summary = {
            "num_problems": len(records),
            "num_samples_per_problem": min(len(r.completions) for r in records),
            "accuracy": float(np.mean([c.correct for c in completions])),
            "truncated_frac": float(np.mean([c.finish_reason == "length" for c in completions])),
            "mean_num_tokens": float(np.mean([c.num_tokens for c in completions])),
            "artifacts": sorted(available),
            "metrics": metrics,
            # На скольких задачах метрика определена (не nan)
            "coverage": {m.name: int(table[m.name].notna().sum()) for m in active},
            "skipped": sorted({m.name for m in self.metrics} - {m.name for m in active}),
        }
        if "greedy" in available:
            summary["greedy_accuracy"] = float(
                np.mean([r.greedy.correct for r in records if r.greedy is not None])
            )
        if "steps" in available:
            summary["steps_coverage"] = float(np.mean([c.steps is not None for c in completions]))
        return table, summary
