"""Шаг 1.5 (GPU): разметка сэмплов через LLM → steps.jsonl (RPD) и code.jsonl (код, H1).

Одна модель на все разметки (``annotators`` в configs/stage/steps.yaml): веса грузятся один раз.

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

from reasoning_diversity.analysis.paraphrases import generate, reannotate_code, select_pairs
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.evaluate import load_run
from reasoning_diversity.records import read_jsonl, write_annotations
from reasoning_diversity.sampling.weights import model_weights

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/steps")
def main(cfg: DictConfig) -> None:
    """Разметить прогон или все прогоны внутри папки."""
    runs = sorted(p.parent for p in Path(cfg.run_dir).rglob("samples.jsonl"))
    if not runs:
        raise FileNotFoundError(f"в {cfg.run_dir} нет samples.jsonl")
    annotators = [instantiate(a) for a in cfg.annotators.values() if a is not None]
    if cfg.paraphrase.enabled:
        source = cfg.code_protocol.source_paraphrases
        if source is not None:
            destinations = {
                run / source: run / cfg.code_protocol.paraphrases_file
                for run in runs
                if not (run / cfg.code_protocol.paraphrases_file).exists()
            }
            for path in destinations:
                if not path.is_file():
                    raise FileNotFoundError(f"нет исходных пар для повторной разметки: {path}")
            code = [annotator for annotator in annotators if annotator.field == "code"]
            if not code:
                raise ValueError("для повторной разметки нужен annotators.code")
            if destinations:
                with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
                    engine = instantiate(cfg.engine, model=weights)
                    for path, destination in destinations.items():
                        records = read_jsonl(path.parent / "samples.jsonl")
                        reannotate_code(path, destination, records, engine, code[0])
                        log.info("%s: повторный перевод в код сохранён", destination)
            return
        todo_pairs = {}
        for run_dir in runs:
            destination = run_dir / cfg.code_protocol.paraphrases_file
            if destination.exists():
                continue
            pairs = select_pairs(load_run(run_dir), annotators, cfg.paraphrase.pairs, cfg.seed)
            if not pairs:
                log.warning("%s: нет пар из разных планов с готовой разметкой", run_dir)
                continue
            todo_pairs[destination] = pairs
        if todo_pairs:
            with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
                engine = instantiate(cfg.engine, model=weights)
                sampling = instantiate(cfg.paraphrase.sampling)
                for destination, pairs in todo_pairs.items():
                    generate(destination, engine, sampling, annotators, pairs)
                    log.info("%s: сохранено пар для теста на парафраз: %d", destination, len(pairs))
        return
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
                path = run_dir / annotator.filename
                temporary = path.with_suffix(".tmp")
                write_annotations(temporary, records, annotator.field)
                temporary.replace(path)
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
