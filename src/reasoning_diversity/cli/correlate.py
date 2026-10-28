"""Шаг 3: корреляции метрик разнообразия с метриками возможностей по набору прогонов.

Пример:
    uv run rd-correlate root=experiments/2026-10-24_12-00-00_dapo_debug
    uv run rd-correlate root=... analysis.bootstrap=0 analysis.plots=false
"""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="correlate")
def main(cfg: DictConfig) -> None:
    """Посчитать корреляции и сохранить таблицы и графики в <root>/analysis."""
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    result = instantiate(cfg.analysis).run(cfg.root, out_dir)
    log.info("Корреляции по моделям:\n%s", result.to_string(index=False))
    log.info("Результаты сохранены в %s", out_dir)


if __name__ == "__main__":
    main()
