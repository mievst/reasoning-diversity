"""Несмещённая оценка pass@k (Chen et al., 2021, Codex).

Для задачи сэмплируем n >= k ответов, из них c верных. Тогда
pass@k = 1 - C(n - c, k) / C(n, k) — вероятность, что среди k случайно
выбранных (без возвращения) из n сэмплов есть хотя бы один верный.
Наивная оценка 1 - (1 - c/n)^k смещена вниз, поэтому её не используем.
"""

from collections.abc import Sequence

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Несмещённая оценка pass@k для одной задачи.

    Args:
        n: Сколько всего сэмплов сгенерировано для задачи.
        c: Сколько из них верных.
        k: Для какого k считаем метрику.

    Returns:
        Оценка pass@k в [0, 1].
    """
    if not 0 <= c <= n:
        raise ValueError(f"нужно 0 <= c <= n, получили c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"нужно 1 <= k <= n, получили k={k}, n={n}")
    if n - c < k:
        return 1.0
    # Численно устойчивый вариант через произведение, как в репозитории human-eval
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def mean_pass_at_k(num_samples: Sequence[int], num_correct: Sequence[int], k: int) -> float:
    """Среднее pass@k по набору задач.

    Args:
        num_samples: Число сэмплов n_i для каждой задачи.
        num_correct: Число верных c_i для каждой задачи.
        k: Для какого k считаем метрику.

    Returns:
        Среднее pass@k по задачам.
    """
    if len(num_samples) != len(num_correct):
        raise ValueError("num_samples и num_correct должны быть одной длины")
    if len(num_samples) == 0:
        raise ValueError("пустой набор задач")
    return float(
        np.mean([pass_at_k(n, c, k) for n, c in zip(num_samples, num_correct, strict=True)])
    )
