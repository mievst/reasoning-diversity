"""Семантическое разнообразие через эмбеддинги ответов целиком (как в SetPO).

Результат зависит от модели эмбеддингов и может отражать поверхностные различия.
По умолчанию — EmbeddingGemma 2: окно 8K токенов, так что трассы до ~8K токенов
эмбеддятся целиком, более длинные обрезаются с конца. Пошаговый вариант — RPD (rpd.py).
"""

from functools import lru_cache
from typing import Any

import numpy as np


def pairwise_cosine_diversity(embeddings: np.ndarray) -> float:
    """Среднее по парам 1 - cos(e_i, e_j).

    Args:
        embeddings: Эмбеддинги ответов на одну задачу, форма [N, D].

    Returns:
        Среднее косинусное расстояние; nan, если ответов меньше двух.
    """
    n = embeddings.shape[0]
    if n < 2:
        return float("nan")
    normed = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
    sim = normed @ normed.T
    upper = sim[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - upper))


@lru_cache(maxsize=4)
def _load_sentence_transformer(
    model_name: str, dtype: str, max_seq_length: int | None, device: str | None
) -> Any:
    """Загрузить модель один раз на процесс.

    Hydra создаёт по объекту на каждую ссылку в конфиге (например, энкодер у
    EmbeddingCosine и у RPD), а веса должны грузиться один раз.
    """
    from sentence_transformers import SentenceTransformer  # ty: ignore[unresolved-import]

    model = SentenceTransformer(model_name, device=device, model_kwargs={"dtype": dtype})
    if max_seq_length is not None:
        model.max_seq_length = max_seq_length
    return model


class SentenceEncoder:
    """Обёртка над sentence-transformers (группа зависимостей gpu); модель грузится лениво."""

    def __init__(
        self,
        model: str,
        prompt_name: str | None = None,
        max_seq_length: int | None = None,
        dtype: str = "auto",
        batch_size: int = 8,
        device: str | None = None,
    ) -> None:
        """Описать энкодер.

        Args:
            model: Модель на HF Hub.
            prompt_name: Имя промпта из конфига модели (у EmbeddingGemma — префикс задачи,
                например ``SentenceSimilarity``); None — без промпта.
            max_seq_length: Окно в токенах; None — как в конфиге модели.
            dtype: Тип весов (``bfloat16``, ``float32``, ``auto``).
            batch_size: Размер батча.
            device: Устройство; None — выберет sentence-transformers.
        """
        self.model_name = model
        self.prompt_name = prompt_name
        self.max_seq_length = max_seq_length
        self.dtype = dtype
        self.batch_size = batch_size
        self.device = device

    def encode(self, texts: list[str]) -> np.ndarray:
        """Эмбеддинги текстов, форма [N, D]."""
        model = _load_sentence_transformer(
            self.model_name, self.dtype, self.max_seq_length, self.device
        )
        embeddings = model.encode(texts, batch_size=self.batch_size, prompt_name=self.prompt_name)
        return np.asarray(embeddings, dtype=np.float32)
