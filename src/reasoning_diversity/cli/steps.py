"""Шаг 1.5 (GPU): свести каждый сэмпл к ключевым шагам через LLM → steps.jsonl (для RPD).

Пример:
    uv run rd-steps run_dir=experiments/2026-10-21_12-00-00_math500_qwen3_0.6b_base
    uv run rd-steps run_dir=... model=qwen3_4b                # экстрактор поменьше
"""

import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.records import read_jsonl, write_steps
from reasoning_diversity.weights import model_weights

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="steps")
def main(cfg: DictConfig) -> None:
    """Извлечь шаги для всех сэмплов прогона."""
    run_dir = Path(cfg.run_dir)
    records = read_jsonl(run_dir / "samples.jsonl")

    with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
        instantiate(cfg.extractor, engine={"model": weights}).extract(records)

    write_steps(run_dir / "steps.jsonl", records)
    completions = [c for r in records for c in r.completions]
    parsed = sum(c.steps is not None for c in completions)
    log.info("Шаги извлечены для %d из %d сэмплов", parsed, len(completions))
    log.info("Шаги сохранены в %s", run_dir / "steps.jsonl")


if __name__ == "__main__":
    main()
