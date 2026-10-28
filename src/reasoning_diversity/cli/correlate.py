"""Шаг 3: анализ набора прогонов — корреляции (вопрос Б) и пары «до → после» (вопрос А).

Пример:
    uv run rd-correlate root=experiments/2026-10-24_12-00-00_dapo_debug
    uv run rd-correlate root=... analysis.bootstrap=0 analysis.plots=false
    uv run rd-correlate root=... ~paired                     # только корреляции
    uv run rd-correlate 'root=[<sweep>,<long-sweep>]' hydra.run.dir=experiments/analysis_all
"""

import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig

from reasoning_diversity.cli import CONFIG_DIR

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="correlate")
def main(cfg: DictConfig) -> None:
    """Посчитать корреляции и парные разницы, сохранить таблицы и графики."""
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    root = list(cfg.root) if isinstance(cfg.root, ListConfig) else cfg.root

    result = instantiate(cfg.analysis).run(root, out_dir)
    log.info("Корреляции по моделям:\n%s", result.to_string(index=False))

    if cfg.get("paired") is not None:
        paired = instantiate(cfg.paired).run(root, out_dir)
        num_pairs = 0 if paired.empty else len(paired[["before", "after"]].drop_duplicates())
        log.info("Пар «до -> после»: %d", num_pairs)
    log.info("Результаты сохранены в %s", out_dir)


if __name__ == "__main__":
    main()
