"""Reasoning Path Divergence (Ju et al., 2025, arXiv 2510.26122).

Решение сначала сводится LLM к 3–5 ключевым шагам (steps.py), каждый шаг эмбеддится
отдельно. Расстояние между решениями A и B (A — с меньшим числом шагов):

    d_i = min_j (1 - cos(e_{a_i}, e_{b_j})),   D(A, B) = mean_i d_i

то есть для каждого шага короткого решения ищем ближайший шаг длинного. Оценка задачи
(Eq. 3) — max_i mean_{j != i} D(S_i, S_j): насколько далеко от остальных самое
«необычное» решение. Для сравнения с другими попарными метриками отдаём и простое
среднее по парам.

По умолчанию всё повторяет код авторов (utils.calculate_rpd_distance,
06_select_problems.py, 07_select_answers.py, лицензия MIT — см. THIRD_PARTY_NOTICES.md).
Где код расходится с текстом статьи или неоднозначен, есть параметры:

- ``tie``: при равном числе шагов авторы берут опорным первое решение (D зависит от
  порядка); ``"mean"`` — усреднить оба направления, чтобы D была симметричной.
- ``criterion`` в ``select_diverse``: в коде следующий ответ выбирается по максимуму
  *среднего* расстояния до уже выбранных; ``"min"`` — max-min вариант.
"""

from typing import Literal

import numpy as np

Tie = Literal["first", "mean"]


def _cosine_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-12)
    b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(min=1e-12)
    return 1.0 - a @ b.T


def rpd_distance(steps_a: np.ndarray, steps_b: np.ndarray, tie: Tie = "first") -> float:
    """Расстояние RPD между двумя решениями.

    Args:
        steps_a: Эмбеддинги шагов первого решения, форма [m, D].
        steps_b: Эмбеддинги шагов второго решения, форма [n, D].
        tie: Что делать при m == n: ``"first"`` — опорное первое (как у авторов),
            ``"mean"`` — среднее двух направлений.

    Returns:
        D(A, B); 1.0, если шаги есть только у одного решения, 0.0 — если ни у одного.
    """
    if len(steps_a) == 0 or len(steps_b) == 0:
        return 1.0 if len(steps_a) or len(steps_b) else 0.0
    if len(steps_a) > len(steps_b):
        steps_a, steps_b = steps_b, steps_a
    dist = _cosine_distances(steps_a, steps_b)
    forward = float(dist.min(axis=1).mean())
    if tie == "mean" and len(steps_a) == len(steps_b):
        return (forward + float(dist.min(axis=0).mean())) / 2
    return forward


def rpd_matrix(step_embeddings: list[np.ndarray], tie: Tie = "first") -> np.ndarray:
    """Матрица попарных расстояний RPD между решениями одной задачи, форма [k, k].

    Как у авторов, считается D(S_i, S_j) для i < j и зеркалится.
    """
    k = len(step_embeddings)
    dist = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            dist[i, j] = dist[j, i] = rpd_distance(step_embeddings[i], step_embeddings[j], tie)
    return dist


def rpd_score(dist: np.ndarray) -> float:
    """Оценка разнообразия задачи (Eq. 3): max_i среднего D(S_i, S_j) по j != i.

    Args:
        dist: Матрица RPD [k, k] (rpd_matrix).

    Returns:
        Оценка; nan, если решений меньше двух (у авторов — 0.0, но такие задачи они
        отбрасывают ещё до подсчёта).
    """
    k = dist.shape[0]
    if k < 2:
        return float("nan")
    return float((dist.sum(axis=1) / (k - 1)).max())


def rpd_mean(dist: np.ndarray) -> float:
    """Среднее RPD по всем парам решений; nan, если решений меньше двух."""
    k = dist.shape[0]
    if k < 2:
        return float("nan")
    return float(dist[np.triu_indices(k, k=1)].mean())


def select_diverse(
    dist: np.ndarray, m: int, criterion: Literal["mean", "min"] = "mean"
) -> list[int]:
    """Жадный отбор m максимально разных решений (07_select_answers.py авторов).

    Первым берём решение с наибольшим средним расстоянием до остальных, дальше каждый
    раз — кандидата, максимально далёкого от уже выбранных.

    Args:
        dist: Матрица RPD [k, k].
        m: Сколько решений выбрать; если решений не больше m, берутся все.
        criterion: Расстояние кандидата до выбранных: ``"mean"`` — среднее (как в коде
            авторов), ``"min"`` — минимальное (max-min).

    Returns:
        Индексы выбранных решений в порядке отбора.
    """
    k = dist.shape[0]
    if m < 1:
        raise ValueError(f"нужно m >= 1, получили m={m}")
    if k <= m:
        return list(range(k))
    reduce = np.mean if criterion == "mean" else np.min
    selected = [int(dist.mean(axis=1).argmax())]
    remaining = [i for i in range(k) if i != selected[0]]
    while len(selected) < m:
        scores = reduce(dist[np.ix_(remaining, selected)], axis=1)
        best = remaining[int(scores.argmax())]
        selected.append(best)
        remaining.remove(best)
    return selected
