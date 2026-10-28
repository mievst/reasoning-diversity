"""Токенная энтропия политики.

Два способа:
- ``token_entropy`` — точная энтропия по полным логитам [T, V]; нужен forward pass
  модели (например, в цикле обучения, как в Diversity-Aware PO).
- ``mean_nll`` — средний -log p сэмплированных токенов. Так как E_{x~p}[-log p(x)] = H(p),
  это несмещённая оценка средней по шагам энтропии, и для неё хватает logprob, которые
  vLLM отдаёт при генерации. Дисперсия выше, чем у точной энтропии.
"""

from collections.abc import Sequence

import numpy as np


def token_entropy(logits: np.ndarray) -> float:
    """Средняя по позициям энтропия распределения следующего токена.

    Args:
        logits: Логиты формы [T, V].

    Returns:
        Средняя энтропия в натах.
    """
    logits = logits - logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    entropy = -(np.exp(log_probs) * log_probs).sum(axis=-1)
    return float(entropy.mean())


def mean_nll(token_logprobs: Sequence[float]) -> float:
    """Средний -log p по сэмплированным токенам (оценка энтропии в натах).

    Args:
        token_logprobs: log p сэмплированного токена на каждом шаге.

    Returns:
        Средний -log p.
    """
    if len(token_logprobs) == 0:
        raise ValueError("пустая последовательность")
    return float(-np.mean(token_logprobs))
