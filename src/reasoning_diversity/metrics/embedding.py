"""Семантическое разнообразие через эмбеддинги ответов целиком (как в SetPO).

Результат зависит от модели эмбеддингов и может отражать поверхностные различия.
По умолчанию — EmbeddingGemma 2: окно 8K токенов, так что трассы до ~8K токенов
эмбеддятся целиком, более длинные обрезаются с конца. Пошаговый вариант — RPD (rpd.py).
"""

import gc
import sys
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


@lru_cache(maxsize=2)
def _load_transformer(model_name: str, dtype: str, revision: str | None, device: str | None) -> Any:
    import torch  # ty: ignore[unresolved-import]
    from transformers import AutoModel, AutoTokenizer  # ty: ignore[unresolved-import]

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name, revision=revision, trust_remote_code=True, dtype=getattr(torch, dtype)
    )
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return tokenizer, model.to(device).eval()


class MeanPoolEncoder:
    """Энкодер на transformers: среднее скрытых состояний по токенам + L2-нормировка.

    Так загружается CodeX-SFT из DivAlgo (``jangraanubhav/codex-sft``, пример из её карточки):
    у модели свой код (``trust_remote_code``), sentence-transformers её не грузит.
    """

    def __init__(
        self,
        model: str,
        max_length: int = 2048,
        dtype: str = "bfloat16",
        batch_size: int = 8,
        revision: str | None = None,
        device: str | None = None,
    ) -> None:
        """Описать энкодер (веса грузятся при первом ``encode``).

        Args:
            model: Модель на HF Hub.
            max_length: Окно в токенах (длинное обрезается с конца).
            dtype: Тип весов (имя атрибута torch).
            batch_size: Размер батча.
            revision: Коммит модели на Hub — зафиксировать чужой код; None — последний.
            device: Устройство; None — cuda, если есть.
        """
        self.model_name = model
        self.max_length = max_length
        self.dtype = dtype
        self.batch_size = batch_size
        self.revision = revision
        self.device = device

    def encode(self, texts: list[str]) -> np.ndarray:
        """Эмбеддинги текстов, форма [N, D], нормированы."""
        import torch  # ty: ignore[unresolved-import]

        tokenizer, model = _load_transformer(
            self.model_name, self.dtype, self.revision, self.device
        )
        chunks = []
        for start in range(0, len(texts), self.batch_size):
            batch = tokenizer(
                texts[start : start + self.batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(model.device)
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
            chunks.append(pooled.cpu().numpy())
        return np.concatenate(chunks) if chunks else np.zeros((0, 0), dtype=np.float32)


def release_models() -> None:
    """Выгрузить все загруженные энкодеры и освободить память GPU."""
    _load_sentence_transformer.cache_clear()
    _load_transformer.cache_clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
