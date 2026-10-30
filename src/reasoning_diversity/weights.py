"""Веса моделей с HF Hub: скачать только нужные файлы и удалить после прогона.

vLLM, получив имя репозитория, качает все ``*.safetensors`` — у Mistral это ещё и копия
весов в mistral-формате (``consolidated.safetensors``). Поэтому качаем сами, по шаблонам,
и отдаём vLLM локальный путь. ``cleanup`` удаляет модель из кэша после прогона: в sweep
модели идут по очереди, и на диске одновременно лежит только одна.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

ALLOW_PATTERNS = [
    "*.safetensors",
    "*.json",
    "*.jinja",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.py",  # trust_remote_code (MiMo, MiniCPM)
    "tokenizer*",
]
IGNORE_PATTERNS = [
    "consolidated*",  # Mistral: те же веса в mistral-формате
    "original/*",
    "*.gguf",
    "onnx/*",
    "openvino/*",
    "*.onnx",
    "*.bin",
    "*.pth",
    "*.pt",
    "*.msgpack",
    "*.h5",
]


def patterns(files: list[str]) -> tuple[list[str], list[str]]:
    """Шаблоны скачивания; если safetensors в репозитории нет — берём ``*.bin``."""
    if any(f.endswith(".safetensors") for f in files):
        return ALLOW_PATTERNS, IGNORE_PATTERNS
    return [*ALLOW_PATTERNS, "*.bin"], [p for p in IGNORE_PATTERNS if p != "*.bin"]


def download_model(repo_id: str) -> str:
    """Скачать нужные файлы модели в кэш HF (``HF_HOME``) и вернуть локальный путь.

    Уже скачанные файлы не качаются повторно; при ``HF_HUB_OFFLINE=1`` берётся кэш.
    """
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if HF_HUB_OFFLINE:
        return snapshot_download(repo_id)
    allow, ignore = patterns(HfApi().list_repo_files(repo_id))
    return snapshot_download(repo_id, allow_patterns=allow, ignore_patterns=ignore)


def remove_model(repo_id: str) -> int:
    """Удалить модель из кэша HF; вернуть, сколько байт освобождено."""
    from huggingface_hub import scan_cache_dir

    cache = scan_cache_dir()
    for repo in cache.repos:
        if repo.repo_id == repo_id and repo.repo_type == "model":
            strategy = cache.delete_revisions(*(r.commit_hash for r in repo.revisions))
            strategy.execute()
            return strategy.expected_freed_size
    return 0


@contextmanager
def model_weights(
    name_or_path: str, download: bool = True, cleanup: bool = False
) -> Generator[str]:
    """Путь к весам на время прогона.

    Args:
        name_or_path: Репозиторий на HF Hub или локальная папка (её не трогаем).
        download: Скачать по шаблонам и отдать локальный путь; иначе — имя как есть
            (тогда vLLM качает сам).
        cleanup: Удалить модель из кэша после прогона (и после ошибки).
    """
    if Path(name_or_path).exists():
        yield name_or_path
        return
    path = download_model(name_or_path) if download else name_or_path
    try:
        yield path
    finally:
        if cleanup:
            freed = remove_model(name_or_path)
            log.info("Модель %s удалена из кэша, освобождено %.1f GB", name_or_path, freed / 1e9)
