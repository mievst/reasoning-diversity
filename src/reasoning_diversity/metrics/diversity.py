"""Метрики разнообразия как классы для сборки из конфига (обёртки над функциями модулей)."""

from itertools import pairwise
from typing import Any, ClassVar

import numpy as np

from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.embedding import pairwise_cosine_diversity
from reasoning_diversity.metrics.equations import div_equ
from reasoning_diversity.metrics.lexical import (
    answer_counts,
    answer_entropy,
    compression_diversity,
    jaccard_similarity,
    tfidf_cosine_diversity,
    tfidf_similarity,
    vendi_score,
)
from reasoning_diversity.metrics.ngram import distinct_n, pairwise_ngram_diversity
from reasoning_diversity.metrics.program import signature_diversity, tree_edit_diversity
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

    Args:
        per_char: Нормировать на символ, а не на токен (имя ``entropy_char``): сумма −log p
            по ответу / длина текста. Энтропия на токен зависит от токенизатора, поэтому
            между семействами моделей сравнима только на символ.
    """

    requires: ClassVar[frozenset[str]] = frozenset({"logprobs"})

    def __init__(self, per_char: bool = False, **kwargs) -> None:
        """Задать нормировку."""
        self.per_char = per_char
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``entropy`` или ``entropy_char``."""
        return "entropy_char" if self.per_char else "entropy"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Среднее по сэмплам ``mean_nll`` (или нат на символ); nan, если логпробов нет."""
        if self.per_char:
            values = [
                c.mean_nll * c.num_tokens / len(c.text)
                for c in completions
                if c.mean_nll is not None and c.text
            ]
        else:
            values = [c.mean_nll for c in completions if c.mean_nll is not None]
        return float(np.mean(values)) if values else float("nan")


class DivEqu(ProblemMetric):
    r"""Div-Equ (Diversity-Aware PO): доля уникальных уравнений в ответах на задачу.

    Args:
        latex_delimiters: Искать формулы и в ``\(...\)``, ``\[...\]``, не только в ``$...$``
            (имя ``div_equ_tex``); по умолчанию — как у авторов.
    """

    def __init__(self, latex_delimiters: bool = False, **kwargs) -> None:
        """Задать, какие формулы искать."""
        self.latex_delimiters = latex_delimiters
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``div_equ`` или ``div_equ_tex``."""
        return "div_equ_tex" if self.latex_delimiters else "div_equ"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """|уникальные| / |все| уравнения; nan, если уравнений нет."""
        return div_equ([c.text for c in completions], self.latex_delimiters)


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


class TfidfCosine(DistinctN):
    """Среднее по парам косинусное расстояние TF-IDF векторов n-грамм (разреженные векторы)."""

    min_samples: ClassVar[int] = 2

    def base_name(self) -> str:
        """``tfidf_n``."""
        return f"tfidf_{self.n}"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Попарная TF-IDF дистанция."""
        return tfidf_cosine_diversity([c.text for c in completions], self.n)


class Vendi(DistinctN):
    """Vendi Score — эффективное число разных ответов (от 1 до числа сэмплов).

    Args:
        n: Порядок n-грамм.
        kernel: Сходство ответов: ``jaccard`` множеств n-грамм или ``tfidf`` (косинус).
    """

    min_samples: ClassVar[int] = 2

    def __init__(self, n: int, kernel: str = "jaccard", **kwargs) -> None:
        """Задать ядро сходства."""
        self.kernel = kernel
        super().__init__(n, **kwargs)

    def base_name(self) -> str:
        """``vendi_jaccard_n`` / ``vendi_tfidf_n``."""
        return f"vendi_{self.kernel}_{self.n}"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Vendi Score по матрице сходства ответов."""
        texts = [c.text for c in completions]
        similarity = tfidf_similarity if self.kernel == "tfidf" else jaccard_similarity
        return vendi_score(similarity(texts, self.n))


class Compression(ProblemMetric):
    """Сжатие: архив всех ответов вместе / сумма архивов по отдельности (1 — общего нет)."""

    min_samples: ClassVar[int] = 2

    def base_name(self) -> str:
        """``compression``."""
        return "compression"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Доля несжимаемого между ответами."""
        return compression_diversity([c.text for c in completions])


class UniqueAnswers(ProblemMetric):
    """Число разных финальных ответов среди сэмплов (покрытие по ответам)."""

    def base_name(self) -> str:
        """``unique_answers``."""
        return "unique_answers"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Число разных ответов; 0, если ответа нет ни в одном сэмпле."""
        return float(len(answer_counts([c.pred for c in completions])))


class AnswerEntropy(ProblemMetric):
    """Энтропия распределения финальных ответов (наты); сэмплы без ответа не считаются."""

    def base_name(self) -> str:
        """``answer_entropy``."""
        return "answer_entropy"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Энтропия ответов; nan, если ответа нет ни в одном сэмпле."""
        return answer_entropy([c.pred for c in completions])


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


class CodeMetric(ProblemMetric):
    """Мера по переводам решений в Python (нужен code.jsonl от rd-steps).

    Args:
        matched_only: Требовать совпадения ответа, а у переводов с ревью — и принятого ревью.
        **kwargs: Общие параметры метрики.
    """

    requires: ClassVar[frozenset[str]] = frozenset({"code"})
    min_samples: ClassVar[int] = 2

    def __init__(self, matched_only: bool = True, **kwargs) -> None:
        """Задать фильтр переводов."""
        self.matched_only = matched_only
        super().__init__(**kwargs)

    def default_name(self) -> str:
        """Как у ``ProblemMetric``, ``_any`` — с непроверенными переводами."""
        return super().default_name() + ("" if self.matched_only else "_any")

    def select(self, record: ProblemSamples) -> list[Completion]:
        """Отобрать переводы по ответу и вердикту ревью, если они обязательны."""
        return [
            c
            for c in super().select(record)
            if c.code is not None
            and (
                not self.matched_only
                or (c.code["matches"] and c.code.get("review_status", "complete") == "complete")
            )
        ]

    @staticmethod
    def codes(completions: list[Completion]) -> list[str]:
        """Тексты программ."""
        return [c.code["code"] for c in completions if c.code is not None]


class CodeAst(CodeMetric):
    """Расстояние правки AST программ по парам / размер самого большого AST (как в DRY-SFT)."""

    def base_name(self) -> str:
        """``code_ast``."""
        return "code_ast"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """AST-разнообразие."""
        return tree_edit_diversity(self.codes(completions))


class CodeSignature(CodeMetric):
    """Попарный 1 − Jaccard базовых или расширенных сигнатур программ."""

    def __init__(self, structured: bool = False, **kwargs) -> None:
        """Включить операторы, их вложенность и нормализацию вызовов."""
        self.structured = structured
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """Имя варианта сигнатуры."""
        return "code_signature_structured" if self.structured else "code_signature"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Разнообразие сигнатур."""
        return signature_diversity(self.codes(completions), structured=self.structured)


class CodeEmbedding(CodeMetric):
    """Попарное косинусное расстояние эмбеддингов программ."""

    def __init__(self, encoder: Any, **kwargs) -> None:
        """Задать энкодер."""
        self.encoder = encoder
        super().__init__(**kwargs)

    def base_name(self) -> str:
        """``code_embedding``."""
        return "code_embedding"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Косинусное разнообразие программ."""
        return pairwise_cosine_diversity(self.encoder.encode(self.codes(completions)))


class CodeVendi(CodeEmbedding):
    """Vendi Score по косинусам эмбеддингов программ (как в DivAlgo, Jangra & Muresan).

    «Эффективное число разных алгоритмов»: от 1 до числа программ. В DivAlgo эмбеддинги —
    от CodeX-SFT (``encoder/codex_sft.yaml``), по верным решениям.
    """

    def base_name(self) -> str:
        """``code_vendi``."""
        return "code_vendi"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Vendi по матрице косинусов."""
        embeddings = self.encoder.encode(self.codes(completions))
        normed = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
        return vendi_score(normed @ normed.T)


class CodeMatchRate(CodeMetric):
    """Доля переводов, которые исполнились и дали ответ трассы (верность перевода)."""

    min_samples: ClassVar[int] = 1

    def __init__(self, **kwargs) -> None:
        """Считается по всем переводам."""
        super().__init__(matched_only=False, **kwargs)

    def default_name(self) -> str:
        """``code_match`` без суффикса ``_any``."""
        return ProblemMetric.default_name(self)

    def base_name(self) -> str:
        """``code_match``."""
        return "code_match"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        """Доля совпавших."""
        return float(np.mean([bool(c.code and c.code["matches"]) for c in completions]))
