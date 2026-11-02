"""Метрики возможностей: pass@k и Potential@k."""

from typing import Literal

from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.pass_at_k import pass_at_k
from reasoning_diversity.records import Completion, ProblemSamples


class PassAtK(ProblemMetric):
    """Несмещённая оценка pass@k (Chen et al., 2021) по сэмплам задачи."""

    def __init__(self, k: int, **kwargs) -> None:
        """Задать k."""
        self.k = k
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``pass@k``."""
        return f"pass@{self.k}"

    def default_name(self) -> str:
        """``@`` уже занят k, поэтому диапазон сэмплов — через ``_n``: ``pass@16_n16``."""
        name = self.base_name() + self.sample_suffix().replace("@", "_n", 1)
        if self.subset != "all":
            name += f"_{self.subset}"
        return name

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """pass@k; nan, если сэмплов меньше k."""
        if len(completions) < self.k:
            return float("nan")
        return pass_at_k(len(completions), sum(c.correct for c in completions), self.k)


class PotentialAtK(PassAtK):
    """Potential@k (Diversity-Aware PO, Eq. 6): потенциальный прирост от RL.

    Potential@k = Σ pass@k(q)·(1 − pass@1(q)) / Σ (1 − pass@1(q)) — то есть pass@k,
    усреднённый по задачам с весом (1 − pass@1). Задачи, которые модель уже решает
    всегда, в оценку не входят.

    Args:
        k: k в pass@k.
        pass1: Откуда брать pass@1: ``greedy`` — жадный ответ (как в статье, нужен
            greedy.jsonl), ``sampled`` — несмещённый pass@1 по тем же сэмплам.
    """

    def __init__(self, k: int, pass1: Literal["greedy", "sampled"] = "greedy", **kwargs) -> None:
        """Задать k и источник pass@1."""
        self.pass1 = pass1
        super().__init__(k, **kwargs)

    def requirements(self) -> frozenset[str]:
        """Жадные ответы нужны только для ``pass1="greedy"``."""
        return frozenset({"greedy"}) if self.pass1 == "greedy" else frozenset()

    def base_name(self) -> str:
        """``potential@k`` (+ ``_sampled`` для pass@1 по сэмплам)."""
        return f"potential@{self.k}" + ("_sampled" if self.pass1 == "sampled" else "")

    def pass_at_1(self, record: ProblemSamples) -> float:
        """pass@1 задачи из выбранного источника."""
        if self.pass1 == "greedy":
            if record.greedy is None:
                raise ValueError(f"нет жадного ответа для задачи {record.problem.id}")
            return float(record.greedy.correct)
        completions = self.in_range(record)
        return sum(c.correct for c in completions) / len(completions)

    def weight(self, record: ProblemSamples) -> float:
        """Вес задачи: 1 − pass@1."""
        return 1.0 - self.pass_at_1(record)


class GainAtK(PotentialAtK):
    """Прирост от сэмплирования для задачи: gain@k = pass@k − pass@1.

    Пер-задачная цель вместо Potential@k: у одной задачи Potential@k вырождается в pass@k
    (вес 1 − pass@1 действует только при усреднении). gain@k велик, когда задача решается
    иногда, но не с первой попытки, и равен 0, когда она решается всегда или никогда.
    Среднее по задачам — аппроксимация Potential@k из Appendix B статьи.
    По умолчанию pass@1 считается по тем же сэмплам (``pass1="sampled"``).
    """

    def __init__(self, k: int, pass1: Literal["greedy", "sampled"] = "sampled", **kwargs) -> None:
        """Задать k и источник pass@1."""
        super().__init__(k, pass1=pass1, **kwargs)

    def base_name(self) -> str:
        """``gain@k`` (+ ``_greedy`` для pass@1 по жадному ответу)."""
        return f"gain@{self.k}" + ("_greedy" if self.pass1 == "greedy" else "")

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:
        """pass@k − pass@1."""
        pass_k = super().compute(record, completions)
        return pass_k - self.pass_at_1(record)

    def weight(self, record: ProblemSamples) -> float:  # noqa: ARG002
        """Все задачи равны."""
        return 1.0


class AnswerRate(ProblemMetric):
    r"""Доля сэмплов, из которых грейдер извлёк ответ (следование формату).

    При строгом грейдере (по умолчанию) это доля ответов с закрытым ``\boxed{}``.

    Низкая доля у базовой модели значит, что её точность и Potential@k занижены
    форматом, а не способностями; по ней удобно фильтровать модели в анализе.
    """

    def base_name(self) -> str:
        """``answer_rate``."""
        return "answer_rate"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Доля сэмплов с извлечённым ответом."""
        return sum(c.pred is not None for c in completions) / len(completions)
