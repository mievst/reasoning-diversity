"""Шаг 2: метрики по сохранённым сэмплам → per_problem.parquet + results.json.

Считается по артефактам прогона (samples.jsonl, greedy.jsonl, steps.jsonl, code.jsonl), без
модели:
новые метрики можно добавлять и пересчитывать на старых сэмплах.

Пример:
    uv run rd-evaluate run_dir=experiments/2026-10-21_12-00-00_math500_qwen3_0.6b_base
    uv run rd-evaluate run_dir=<sweep-папка> metrics=dapo   # все прогоны sweep-а
    uv run rd-evaluate run_dir=... ~metrics.embedding ~metrics.rpd
    uv run rd-evaluate run_dir=... grader.strict=false   # ответ не только из boxed
    uv run rd-evaluate run_dir=... ~grader               # оценки, записанные при семплировании
    # Отдельный эксперимент на тех же сэмплах: результаты в своей папке, сэмплы не трогаем
    uv run rd-evaluate run_dir=experiments/dapo_wave1 out_dir=experiments/rpd/dapo_wave1 metrics=rpd
"""

import json
import logging
import shutil
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.analysis.evaluation import Evaluator
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.records import (
    ANNOTATIONS,
    ProblemSamples,
    attach_annotations,
    attach_greedy,
    read_jsonl,
)

log = logging.getLogger(__name__)


def load_run(run_dir: Path, grader: MathVerifyGrader | None = None) -> list[ProblemSamples]:
    """Сэмплы прогона со всеми артефактами (жадные ответы, разметка rd-steps).

    Если задан ``grader``, ответы перепроверяются им (в памяти, файлы не меняются).
    """
    records = read_jsonl(run_dir / "samples.jsonl")
    if (run_dir / "greedy.jsonl").exists():
        attach_greedy(run_dir / "greedy.jsonl", records)
    for field, filename in ANNOTATIONS.items():
        if (run_dir / filename).exists():
            attach_annotations(run_dir / filename, records, field)
    if grader is not None:
        grader.grade_all(records)
    return records


def evaluate_run(
    run_dir: Path,
    evaluator: Evaluator,
    grader: MathVerifyGrader | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Посчитать метрики одного прогона и сохранить результаты в его папку.

    Если задан ``grader``, ответы перепроверяются им (в памяти, сэмплы не меняются):
    правила проверки можно поменять, не перезапуская семплирование. Если задан ``out_dir``,
    результаты и копия ``meta.json`` пишутся туда, а папка с сэмплами не меняется.
    """
    out_dir = out_dir or run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir != run_dir and (run_dir / "meta.json").exists():
        shutil.copy(run_dir / "meta.json", out_dir / "meta.json")
    records = load_run(run_dir, grader)
    table, summary = evaluator.evaluate(records)
    table.to_parquet(out_dir / "per_problem.parquet", index=False)
    (out_dir / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/evaluate")
def main(cfg: DictConfig) -> None:
    """Посчитать метрики для прогона или всех прогонов внутри папки."""
    runs = sorted(p.parent for p in Path(cfg.run_dir).rglob("samples.jsonl"))
    if not runs:
        raise FileNotFoundError(f"в {cfg.run_dir} нет samples.jsonl")
    evaluator = Evaluator(list(instantiate(cfg.metrics).values()))
    grader = instantiate(cfg.grader) if cfg.get("grader") is not None else None
    root, out_root = Path(cfg.run_dir), Path(cfg.out_dir)
    for run_dir in runs:
        summary = evaluate_run(run_dir, evaluator, grader, out_root / run_dir.relative_to(root))
        log.info("%s: %s", run_dir.name, summary["metrics"])


if __name__ == "__main__":
    main()
