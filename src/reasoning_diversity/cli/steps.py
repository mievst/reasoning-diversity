"""Шаг 1.5 (GPU): разметка сэмплов через LLM → steps.jsonl (RPD) и code.jsonl (код, H1).

Одна модель на все разметки (``annotators`` в configs/steps.yaml): веса грузятся один раз.

Пример:
    uv run rd-steps run_dir=experiments/dapo_wave1           # все прогоны внутри папки
    uv run rd-steps run_dir=... '~annotators.code'            # только шаги для RPD
    uv run rd-steps run_dir=... model=qwen3_4b                # модель поменьше
    uv run rd-steps run_dir=... annotators.steps.num_samples=null   # все сэмплы, не 16

Готовые файлы разметки пропускаются: упавший запуск можно повторить.
"""

import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.records import read_jsonl, write_annotations
from reasoning_diversity.weights import model_weights

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="steps")
def main(cfg: DictConfig) -> None:
    """Разметить прогон или все прогоны внутри папки."""
    runs = sorted(p.parent for p in Path(cfg.run_dir).rglob("samples.jsonl"))
    if not runs:
        raise FileNotFoundError(f"в {cfg.run_dir} нет samples.jsonl")
    annotators = [instantiate(a) for a in cfg.annotators.values() if a is not None]
    todo = {
        run_dir: [a for a in annotators if not (run_dir / a.filename).exists()] for run_dir in runs
    }
    todo = {run_dir: todo_run for run_dir, todo_run in todo.items() if todo_run}
    log.info("Прогонов: %d, размечать: %d", len(runs), len(todo))
    if not todo:
        return

    with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
        engine = instantiate(cfg.engine, model=weights)
        for run_dir, run_annotators in todo.items():
            records = read_jsonl(run_dir / "samples.jsonl")
            for annotator in run_annotators:
                annotator.annotate(engine, records)
                write_annotations(run_dir / annotator.filename, records, annotator.field)
                completions = [c for r in records for c in r.completions]
                done = [getattr(c, annotator.field) for c in completions]
                log.info(
                    "%s: %s — размечено %d сэмплов",
                    run_dir,
                    annotator.filename,
                    sum(v is not None for v in done),
                )


if __name__ == "__main__":
    main()
