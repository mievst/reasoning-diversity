"""Лексическое разнообразие набора ответов на одну задачу через n-граммы.

Предупреждение из литературы (Lee et al., «Are We Measuring Strategy or Phrasing?»):
n-граммные метрики меряют в основном формулировки, а не подходы к решению.
Нужны как базовая линия для сравнения.
"""

import re
from collections.abc import Sequence
from itertools import combinations

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> list[str]:
    """Простая токенизация: слова и отдельные знаки, в нижнем регистре."""
    return _TOKEN_RE.findall(text.lower())


def ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    """Все n-граммы последовательности."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: Sequence[str], n: int) -> float:
    """Distinct-n: доля уникальных n-грамм среди всех n-грамм набора ответов.

    Зависит от длины ответов: длинные трассы дают меньший distinct-n при прочих равных.

    Args:
        texts: Ответы на одну задачу.
        n: Порядок n-грамм.

    Returns:
        Значение в [0, 1]; nan, если n-грамм нет.
    """
    all_ngrams = [g for text in texts for g in ngrams(tokenize(text), n)]
    if not all_ngrams:
        return float("nan")
    return len(set(all_ngrams)) / len(all_ngrams)


def pairwise_ngram_diversity(texts: Sequence[str], n: int) -> float:
    """Среднее по парам ответов 1 - Jaccard(множества n-грамм).

    Args:
        texts: Ответы на одну задачу.
        n: Порядок n-грамм.

    Returns:
        Значение в [0, 1]; nan, если ответов меньше двух.
    """
    sets = [set(ngrams(tokenize(text), n)) for text in texts]
    if len(sets) < 2:
        return float("nan")
    distances = []
    for a, b in combinations(sets, 2):
        union = a | b
        distances.append(1.0 - len(a & b) / len(union) if union else 0.0)
    return sum(distances) / len(distances)
