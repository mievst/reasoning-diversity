"""Дешёвые меры разнообразия набора ответов на одну задачу: без модели, только CPU.

- TF-IDF: разреженные векторы n-грамм, среднее попарное косинусное расстояние;
- Vendi Score: «эффективное число разных ответов» по матрице сходства;
- сжатие: насколько ответы повторяют друг друга с точки зрения архиватора;
- ответы: число разных финальных ответов и энтропия их распределения.

Как и n-граммы (ngram.py), текстовые меры ловят прежде всего формулировки и зависят от
длины ответов — это базовые линии, а не меры разнообразия подходов.
"""

import lzma
import math
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from scipy import sparse

from reasoning_diversity.metrics.ngram import ngrams, tokenize

_LZMA_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 6}]  # словарь 8 MB: видит все 64 ответа


@lru_cache(maxsize=256)
def _tokens(text: str) -> tuple[str, ...]:
    """Токены ответа; кэш — чтобы несколько метрик не токенизировали один текст заново."""
    return tuple(tokenize(text))


def count_matrix(texts: Sequence[str], n: int) -> sparse.csr_array:
    """Счётчики n-грамм: строка — ответ, столбец — n-грамма (словарь по этим ответам)."""
    vocab: dict[tuple[str, ...], int] = {}
    rows, cols, values = [], [], []
    for row, text in enumerate(texts):
        for gram, count in Counter(ngrams(_tokens(text), n)).items():
            rows.append(row)
            cols.append(vocab.setdefault(gram, len(vocab)))
            values.append(count)
    shape = (len(texts), max(len(vocab), 1))
    return sparse.csr_array((values, (rows, cols)), shape=shape, dtype=np.float64)


def _mean_distance(similarity: np.ndarray) -> float:
    """Среднее 1 − сходство по парам разных ответов."""
    upper = similarity[np.triu_indices(similarity.shape[0], k=1)]
    return float(np.mean(1.0 - upper))


def tfidf_similarity(texts: Sequence[str], n: int = 1) -> np.ndarray:
    """Матрица косинусов TF-IDF векторов ответов.

    IDF считается по ответам на эту же задачу (сглаженный, как в scikit-learn):
    слова из условия, которые есть во всех ответах, получают минимальный вес.
    Пустой ответ — нулевой вектор: сходство 0 со всеми, 1 с самим собой.
    """
    counts = count_matrix(texts, n)
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log((1 + len(texts)) / (1 + df)) + 1.0
    weighted = counts.multiply(idf[None, :]).tocsr()
    norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    weighted = weighted.multiply(1.0 / np.clip(norms, 1e-12, None)[:, None]).tocsr()
    similarity = (weighted @ weighted.T).toarray()
    np.fill_diagonal(similarity, 1.0)
    return np.clip(similarity, 0.0, 1.0)


def tfidf_cosine_diversity(texts: Sequence[str], n: int = 1) -> float:
    """Среднее по парам 1 − cos TF-IDF векторов; nan, если ответов меньше двух."""
    if len(texts) < 2:
        return float("nan")
    return _mean_distance(tfidf_similarity(texts, n))


def jaccard_similarity(texts: Sequence[str], n: int) -> np.ndarray:
    """Матрица Jaccard множеств n-грамм ответов (два пустых ответа — сходство 1)."""
    present = (count_matrix(texts, n) > 0).astype(np.float64)
    inter = (present @ present.T).toarray()
    sizes = np.asarray(present.sum(axis=1)).ravel()
    union = sizes[:, None] + sizes[None, :] - inter
    return np.where(union > 0, inter / np.clip(union, 1.0, None), 1.0)


def vendi_score(similarity: np.ndarray) -> float:
    """Vendi Score (Friedman & Dieng, 2023): exp энтропии собственных чисел K / N.

    От 1 (все ответы одинаковы) до N (все попарно непохожи) — «эффективное число
    разных ответов». ``similarity`` — симметричная PSD-матрица с единицами на диагонали.
    """
    n = similarity.shape[0]
    if n == 0:
        return float("nan")
    eigenvalues = np.linalg.eigvalsh(similarity / n)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(np.exp(-np.sum(eigenvalues * np.log(eigenvalues))))


def _compressed_size(text: str) -> int:
    data = text.encode("utf-8")
    return len(lzma.compress(data, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS))


def compression_diversity(texts: Sequence[str]) -> float:
    """Размер архива всех ответов вместе / сумма размеров архивов по отдельности.

    1 — архиватор не нашёл между ответами ничего общего, 1/N — ответы одинаковы.
    Повторы внутри одного ответа (зацикливание) в обе части входят одинаково, поэтому
    мера про сходство между ответами, а не про длину или зацикленность.

    Returns:
        Значение в (0, 1]; nan, если непустых ответов меньше двух.
    """
    texts = [t for t in texts if t]
    if len(texts) < 2:
        return float("nan")
    separate = sum(_compressed_size(t) for t in texts)
    return min(1.0, _compressed_size("\n".join(texts)) / separate)


def answer_counts(answers: Sequence[str | None]) -> list[int]:
    """Сколько раз встретился каждый финальный ответ (сэмплы без ответа не считаются).

    Ответы сравниваются как строки после разбора грейдером: ``1/2`` и ``0.5`` — разные.
    """
    return list(Counter(a for a in answers if a is not None).values())


def answer_entropy(answers: Sequence[str | None]) -> float:
    """Энтропия Шеннона (в натах) распределения финальных ответов; nan, если ответов нет."""
    counts = answer_counts(answers)
    if not counts:
        return float("nan")
    total = sum(counts)
    return -sum(c / total * math.log(c / total) for c in counts) + 0.0
