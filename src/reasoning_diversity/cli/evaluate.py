"""Шаг 2: метрики по сохранённым сэмплам → per_problem.parquet + results.json.

Считается по артефактам прогона (samples.jsonl, greedy.jsonl, steps.jsonl), без модели:
новые метрики можно добавлять и пересчитывать на старых сэмплах.

Пример:
    uv run rd-evaluate run_dir=experiments/2026-10-21_12-00-00_math500_qwen3_0.6b_base
    uv run rd-evaluate run_dir=<sweep-папка> metrics=dapo   # все прогоны sweep-а
    uv run rd-evaluate run_dir=... ~metrics.embedding ~metrics.rpd
"""

import json
import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.evaluation import Evaluator
from reasoning_diversity.records import attach_greedy, attach_steps, read_jsonl

log = logging.getLogger(__name__)


def evaluate_run(run_dir: Path, evaluator: Evaluator) -> dict:
    """Посчитать метрики одного прогона и сохранить результаты в его папку."""
    records = read_jsonl(run_dir / "samples.jsonl")
    if (run_dir / "greedy.jsonl").exists():
        attach_greedy(run_dir / "greedy.jsonl", records)
    if (run_dir / "steps.jsonl").exists():
        attach_steps(run_dir / "steps.jsonl", records)

    table, summary = evaluator.evaluate(records)
    table.to_parquet(run_dir / "per_problem.parquet", index=False)
    (run_dir / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="evaluate")
def main(cfg: DictConfig) -> None:
    """Посчитать метрики для прогона или всех прогонов внутри папки."""
    runs = sorted(p.parent for p in Path(cfg.run_dir).rglob("samples.jsonl"))
    if not runs:
        raise FileNotFoundError(f"в {cfg.run_dir} нет samples.jsonl")
    evaluator = Evaluator(list(instantiate(cfg.metrics).values()))
    for run_dir in runs:
        summary = evaluate_run(run_dir, evaluator)
        log.info("%s: %s", run_dir.name, summary["metrics"])


if __name__ == "__main__":
    main()
