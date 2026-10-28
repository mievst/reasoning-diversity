"""Базовый класс метрики, которая считается по сэмплам одной задачи.

Все метрики считаются после семплирования по сохранённым артефактам прогона, поэтому
один и тот же ``samples.jsonl`` переиспользуется для любых новых метрик. Что метрике
нужно кроме текстов, она объявляет в ``requires``:

- ``logprobs`` — ``mean_nll`` из семплирования (энтропия);
- ``greedy``   — жадные ответы, ``greedy.jsonl`` (pass@1 в Potential@k);
- ``steps``    — шаги решений, ``steps.jsonl`` от ``rd-steps`` (RPD).

Evaluator пропускает метрику, если нужного артефакта в прогоне нет.
"""

from abc import ABC, abstractmethod
from typing import ClassVar, Literal

from reasoning_diversity.records import Completion, ProblemSamples

Subset = Literal["all", "correct", "complete"]


class ProblemMetric(ABC):
    """Метрика по сэмплам одной задачи; по прогону — (взвешенное) среднее по задачам.

    Args:
        name: Имя колонки в таблицах; по умолчанию строится из параметров.
        subset: По каким сэмплам считать: ``all``; ``correct`` — только верные;
            ``complete`` — только дописанные (не обрезанные по длине: обрезанные часто
            зациклены и искажают и точность, и разнообразие).
        num_samples: Сколько сэмплов задачи взять (например, 16, как в статье, при
            n = 64); None — все, начиная с ``offset``.
        offset: С какого сэмпла начинать. Позволяет считать разнообразие и цель по
            непересекающимся сэмплам (например, 0–32 и 32–64), чтобы общий шум
            сэмплирования не создавал ложную корреляцию.
    """

    requires: ClassVar[frozenset[str]] = frozenset()
    min_samples: ClassVar[int] = 1

    def __init__(
        self,
        name: str | None = None,
        subset: Subset = "all",
        num_samples: int | None = None,
        offset: int = 0,
    ) -> None:
        """Общие параметры метрики."""
        self.subset = subset
        self.num_samples = num_samples
        self.offset = offset
        self.name = name or self.default_name()

    def sample_suffix(self) -> str:
        """``@m`` для первых m сэмплов, ``@a:b`` — для диапазона, пусто — для всех."""
        if self.offset:
            end = "" if self.num_samples is None else str(self.offset + self.num_samples)
            return f"@{self.offset}:{end}"
        return "" if self.num_samples is None else f"@{self.num_samples}"

    def default_name(self) -> str:
        """Имя по умолчанию: ``<base>[@m | @a:b][_correct | _complete]``."""
        name = self.base_name() + self.sample_suffix()
        if self.subset != "all":
            name += f"_{self.subset}"
        return name

    @abstractmethod
    def base_name(self) -> str:
        """Короткое имя метрики без суффиксов."""

    def in_range(self, record: ProblemSamples) -> list[Completion]:
        """Сэмплы задачи из диапазона ``offset`` / ``num_samples`` (без фильтра subset)."""
        end = None if self.num_samples is None else self.offset + self.num_samples
        return record.completions[self.offset : end]

    def select(self, record: ProblemSamples) -> list[Completion]:
        """Сэмплы, на которых считается метрика."""
        completions = self.in_range(record)
        if self.subset == "correct":
            completions = [c for c in completions if c.correct]
        elif self.subset == "complete":
            completions = [c for c in completions if c.finish_reason != "length"]
        return completions

    def __call__(self, record: ProblemSamples) -> float:
        """Значение для задачи; nan, если сэмплов меньше ``min_samples``."""
        completions = self.select(record)
        if len(completions) < self.min_samples:
            return float("nan")
        return self.compute(record, completions)

    @abstractmethod
    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:
        """Значение метрики по выбранным сэмплам задачи."""

    def requirements(self) -> frozenset[str]:
        """Какие артефакты прогона нужны метрике (по умолчанию — ``requires`` класса)."""
        return self.requires

    def weight(self, record: ProblemSamples) -> float:  # noqa: ARG002
        """Вес задачи при усреднении по прогону (по умолчанию все задачи равны)."""
        return 1.0
