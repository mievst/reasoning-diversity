"""Метрики разнообразия как классы для сборки из конфига (обёртки над функциями модулей)."""

from itertools import pairwise
from typing import Any, ClassVar

import numpy as np

from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.embedding import pairwise_cosine_diversity
from reasoning_diversity.metrics.equations import div_equ
from reasoning_diversity.metrics.ngram import distinct_n, pairwise_ngram_diversity
from reasoning_diversity.metrics.rpd import Tie, rpd_matrix, rpd_mean, rpd_score
from reasoning_diversity.records import Completion, ProblemSamples


class TokenEntropy(ProblemMetric):
    """Средний −log p сэмплированных токенов — оценка токенной энтропии политики.

    Чью энтропию — задаёт ``engine.logprobs_mode`` при семплировании (в meta.json):
    по умолчанию ``processed_logprobs`` — распределения, из которого сэмплировали
    (с температурой); при ``raw_logprobs`` и T ≠ 1 это кросс-энтропия с «сырой» моделью.

    На уровне сэмпла совпадает со слагаемым J_div из Diversity-Aware PO (Eq. 8–9,
    с ``subset="correct"`` — их вариант только по верным сэмплам). Для задачи —
    среднее по сэмплам.
    """

    requires: ClassVar[frozenset[str]] = frozenset({"logprobs"})

    def base_name(self) -> str:
        """``entropy``."""
        return "entropy"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Среднее ``mean_nll`` по сэмплам; nan, если логпробов нет."""
        values = [c.mean_nll for c in completions if c.mean_nll is not None]
        return float(np.mean(values)) if values else float("nan")


class DivEqu(ProblemMetric):
    """Div-Equ (Diversity-Aware PO): доля уникальных уравнений в ответах на задачу."""

    def base_name(self) -> str:
        """``div_equ``."""
        return "div_equ"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """|уникальные| / |все| уравнения; nan, если уравнений нет."""
        return div_equ([c.text for c in completions])


class DistinctN(ProblemMetric):
    """Distinct-n: доля уникальных n-грамм в наборе ответов."""

    def __init__(self, n: int, **kwargs) -> None:
        """Задать порядок n-грамм."""
        self.n = n
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``distinct_n``."""
        return f"distinct_{self.n}"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Distinct-n по ответам."""
        return distinct_n([c.text for c in completions], self.n)


class PairwiseNgram(DistinctN):
    """Среднее по парам ответов 1 − Jaccard множеств n-грамм."""

    min_samples: ClassVar[int] = 2

    def base_name(self) -> str:
        """``pairwise_ngram_n``."""
        return f"pairwise_ngram_{self.n}"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Попарная n-граммная дистанция."""
        return pairwise_ngram_diversity([c.text for c in completions], self.n)


class EmbeddingCosine(ProblemMetric):
    """Среднее попарное косинусное расстояние эмбеддингов ответов целиком."""

    min_samples: ClassVar[int] = 2

    def __init__(self, encoder: Any, **kwargs) -> None:
        """Задать энкодер (объект с методом ``encode(list[str]) -> np.ndarray``)."""
        self.encoder = encoder
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``embedding_cosine``."""
        return "embedding_cosine"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Попарная косинусная дистанция."""
        return pairwise_cosine_diversity(self.encoder.encode([c.text for c in completions]))


class RPD(ProblemMetric):
    """Reasoning Path Divergence по шагам решений (нужен steps.jsonl от rd-steps).

    Args:
        encoder: Энкодер шагов.
        tie: Опорное решение при равном числе шагов (см. metrics/rpd.py).
        aggregate: ``score`` — оценка задачи из статьи (Eq. 3), ``mean`` — среднее по парам.
    """

    requires: ClassVar[frozenset[str]] = frozenset({"steps"})
    min_samples: ClassVar[int] = 2

    def __init__(
        self, encoder: Any, tie: Tie = "first", aggregate: str = "score", **kwargs
    ) -> None:
        """Задать энкодер и вариант RPD."""
        self.encoder = encoder
        self.tie = tie
        self.aggregate = aggregate
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``rpd_score`` / ``rpd_mean``."""
        return f"rpd_{self.aggregate}"

    def select(self, record: ProblemSamples) -> list[Completion]:
        """Только сэмплы с извлечёнными шагами (без шагов авторы решения исключают)."""
        return [c for c in super().select(record) if c.steps]

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """RPD по шагам; все шаги задачи кодируются одним батчем."""
        steps = [c.steps or [] for c in completions]
        flat = self.encoder.encode([s for solution in steps for s in solution])
        bounds = np.cumsum([0, *(len(solution) for solution in steps)])
        embeddings = [flat[lo:hi] for lo, hi in pairwise(bounds)]
        dist = rpd_matrix(embeddings, self.tie)
        return rpd_score(dist) if self.aggregate == "score" else rpd_mean(dist)
