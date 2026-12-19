"""Скачать заранее всё, что нужно экспериментам с HF Hub, и посчитать объём трафика.

Список берётся из тех же конфигов, что и у прогонов: модели из sweep-ов экспериментов,
экстрактор шагов (``steps.yaml``), энкодеры (``encoder/``) и бенчмарки (``benchmark/``).
Качаются только файлы, которые читает vLLM / sentence-transformers: safetensors, конфиги,
токенайзеры; дубли весов в других форматах (consolidated, original/, gguf, onnx) — нет.
После скачивания прогоны можно запускать без сети: ``HF_HUB_OFFLINE=1``.

Если диска на всё не хватает, заранее качать модели не нужно: ``rd-sample`` сам качает
модель перед прогоном, а с ``weights.cleanup=true`` удаляет её после (см. ``weights.py``).

Пример:
    uv run rd-prefetch --dry-run                         # только посчитать объём
    uv run rd-prefetch                                   # три волны + extras
    uv run rd-prefetch --dry-run --experiments dapo_wave1   # только ядро
    uv run rd-prefetch --experiments dapo_debug --no-extras
    uv run rd-prefetch --dry-run --wheels                # + Python-пакеты из uv.lock
"""

import argparse
import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path

from omegaconf import OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.sampling.weights import download_model, patterns

log = logging.getLogger(__name__)

CONFIGS = Path(CONFIG_DIR)


@dataclass(frozen=True)
class Item:
    """Репозиторий на HF Hub и зачем он нужен."""

    repo_id: str
    repo_type: str  # model | dataset
    role: str


def experiment_models(name: str) -> list[str]:
    """Имена карточек моделей из sweep-а эксперимента (или из его defaults)."""
    cfg = OmegaConf.load(CONFIGS / "experiment" / f"{name}.yaml")
    params = OmegaConf.select(cfg, "hydra.sweeper.params.model")
    if params is not None:
        return [m.strip() for m in str(params).split(",") if m.strip()]
    model = OmegaConf.select(cfg, "model")
    return [m.strip() for m in str(model).split(",")] if model is not None else []


def model_repo(model: str) -> str:
    """``name_or_path`` из карточки модели."""
    return str(OmegaConf.load(CONFIGS / "model" / f"{model}.yaml").name_or_path)


def collect(experiments: list[str], extras: bool) -> list[Item]:
    """Все репозитории для экспериментов, без повторов."""
    items = [
        Item(model_repo(m), "model", f"{e}:{m}") for e in experiments for m in experiment_models(e)
    ]
    if extras:
        steps = OmegaConf.load(CONFIGS / "stage" / "steps.yaml")
        extractor = next(d["/model"] for d in steps.defaults if "/model" in d)
        items.append(Item(model_repo(extractor), "model", "rd-steps"))
        for path in sorted((CONFIGS / "encoder").glob("*.yaml")):
            items.append(Item(str(OmegaConf.load(path).model), "model", f"encoder:{path.stem}"))
        for path in sorted((CONFIGS / "benchmark").glob("*.yaml")):
            benchmark = OmegaConf.load(path)
            # Остальные бенчмарки — не с HF Hub (approaches_free без _target_: наследует approaches)
            if str(OmegaConf.select(benchmark, "_target_", default="")).endswith("HFBenchmark"):
                items.append(Item(str(benchmark.path), "dataset", f"benchmark:{path.stem}"))

    unique: dict[tuple[str, str], Item] = {}
    for item in items:
        unique.setdefault((item.repo_id, item.repo_type), item)
    return list(unique.values())


def repo_size(item: Item) -> tuple[int, str]:
    """Размер того, что будет скачано (байт), и примечание (gated / ошибка)."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import filter_repo_objects

    api = HfApi()
    if item.repo_type == "dataset":
        info = api.dataset_info(item.repo_id, files_metadata=True)
        return sum(s.size or 0 for s in info.siblings or []), ""

    info = api.model_info(item.repo_id, files_metadata=True)
    siblings = {s.rfilename: s.size or 0 for s in info.siblings or []}
    allow, ignore = patterns(list(siblings))
    selected = filter_repo_objects(list(siblings), allow_patterns=allow, ignore_patterns=ignore)
    note = "gated: нужен HF_TOKEN и принятая лицензия" if info.gated else ""
    return sum(siblings[f] for f in selected), note


def download(item: Item) -> None:
    """Скачать репозиторий в кэш HF (``HF_HOME``)."""
    from huggingface_hub import snapshot_download

    if item.repo_type == "dataset":
        snapshot_download(item.repo_id, repo_type="dataset")
    else:
        download_model(item.repo_id)


def wheels_size(lock: Path) -> int:
    """Грубая оценка объёма Python-пакетов для Linux x86_64 / CPython 3.12 по ``uv.lock``.

    Для каждого пакета берётся самый большой подходящий wheel (оценка сверху).
    """
    packages = tomllib.loads(lock.read_text(encoding="utf-8")).get("package", [])
    total = 0
    for package in packages:
        sizes = [
            w.get("size", 0)
            for w in package.get("wheels", [])
            if _linux_wheel(w.get("url", w.get("path", "")).rsplit("/", 1)[-1])
        ]
        if sizes:
            total += max(sizes)
        elif "sdist" in package:
            total += package["sdist"].get("size", 0)
    return total


def _linux_wheel(filename: str) -> bool:
    parts = filename.removesuffix(".whl").split("-")
    if len(parts) < 5:
        return False
    python, abi, platform = parts[-3:]
    python_ok = "cp312" in python or "py3" in python or abi == "abi3"
    platform_ok = platform == "any" or ("linux" in platform and "x86_64" in platform)
    return python_ok and platform_ok


def human(num_bytes: float) -> str:
    """Размер в GB с одной цифрой после запятой."""
    return f"{num_bytes / 1e9:.1f} GB"


def main() -> None:
    """Посчитать объём и (без ``--dry-run``) скачать."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    waves = ["dapo_wave1", "dapo_wave2", "dapo_wave3"]
    parser.add_argument("--experiments", nargs="+", default=waves)
    parser.add_argument(
        "--no-extras",
        dest="extras",
        action="store_false",
        help="без экстрактора шагов, энкодеров и бенчмарков",
    )
    parser.add_argument("--dry-run", action="store_true", help="только посчитать объём")
    parser.add_argument("--wheels", action="store_true", help="оценить и Python-пакеты (uv.lock)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    items = collect(args.experiments, args.extras)
    total = 0
    for item in items:
        try:
            size, note = repo_size(item)
        except Exception as error:  # сеть / доступ: показать и идти дальше
            size, note = 0, f"не удалось получить размер: {type(error).__name__}"
        total += size
        log.info("%9s  %-50s %-35s %s", human(size), item.repo_id, item.role, note)
    log.info("%9s  итого с HF Hub: %d репозиториев", human(total), len(items))

    if args.wheels:
        lock = CONFIGS.parent / "uv.lock"
        log.info("%9s  Python-пакеты (uv.lock, оценка сверху)", human(wheels_size(lock)))

    if args.dry_run:
        return
    for item in items:
        log.info("Скачиваю %s", item.repo_id)
        download(item)
    log.info("Готово. Прогоны без сети: HF_HUB_OFFLINE=1 uv run rd-sample ...")


if __name__ == "__main__":
    main()
