"""Шаг 1 (GPU): сгенерировать сэмплы и проверить ответы → samples.jsonl (+ greedy.jsonl).

Примеры:
    uv run rd-sample                                        # дефолты из configs/stage/sample.yaml
    uv run rd-sample model=qwen2.5_math_1.5b benchmark.limit=20 sampling.n=8
    uv run rd-sample model=qwen2.5_math_1.5b greedy=enabled      # + жадный проход для Potential@k
    uv run rd-sample experiment=dapo_debug                  # sweep по моделям из эксперимента
    uv run rd-sample experiment=dapo_wave1 weights.cleanup=true   # мало диска: удалять модель после

Продолжить упавший sweep — та же команда с папкой прошлого sweep-а; готовые модели
(есть meta.json и сэмплы с теми же параметрами) пропускаются, их веса не качаются:
    uv run rd-sample experiment=dapo_wave1 hydra.sweep.dir=experiments/<папка sweep-а>

Задачи идут порциями (chunk_size): готовые порции сразу на диске, а не в памяти. Прогон,
упавший посередине, с теми же параметрами продолжается с первой недописанной порции.
"""

import json
import logging
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.records import Problem, complete_problem_ids, read_jsonl, write_jsonl
from reasoning_diversity.sampling.engine import SamplingConfig
from reasoning_diversity.sampling.weights import model_weights
from reasoning_diversity.utils import git_commit

log = logging.getLogger(__name__)

# Поля meta.json, которые должны совпасть, чтобы прогон считался готовым
RUN_KEYS = ("model", "model_path", "benchmark", "num_problems", "sampling", "greedy")
# Параметры незаконченного прогона; удаляется, когда готов meta.json
PARTIAL_META = "partial.meta.json"


def run_meta(cfg: DictConfig, num_problems: int) -> dict:
    """Описание прогона для meta.json."""
    greedy = cfg.get("greedy")
    return {
        "model": cfg.model.name,
        "model_path": cfg.model.name_or_path,
        "family": cfg.model.get("family"),
        "stage": cfg.model.get("stage"),
        "benchmark": cfg.benchmark.name,
        "num_problems": num_problems,
        "sampling": OmegaConf.to_container(cfg.sampling, resolve=True),
        "greedy": None if greedy is None else OmegaConf.to_container(greedy, resolve=True),
        "logprobs_mode": cfg.engine.get("logprobs_mode"),
    }


def _read_meta(meta_path: Path) -> dict:
    """Прочитать метаданные, в том числе прогоны до переноса SamplingConfig."""
    saved = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("sampling", "greedy"):
        options = saved.get(key)
        if options and options.get("_target_") == "reasoning_diversity.engine.SamplingConfig":
            options["_target_"] = f"{SamplingConfig.__module__}.{SamplingConfig.__name__}"
    return saved


def changed_keys(meta_path: Path, meta: dict) -> list[str]:
    """Какие параметры прогона в сохранённом файле отличаются от текущих."""
    saved = _read_meta(meta_path)
    return [key for key in RUN_KEYS if saved.get(key) != meta[key]]


def longer_only(old: dict | None, new: dict | None) -> bool:
    """Параметры прохода отличаются только бо́льшим лимитом длины."""
    if not old or not new:
        return False
    rest_old = {k: v for k, v in old.items() if k != "max_new_tokens"}
    rest_new = {k: v for k, v in new.items() if k != "max_new_tokens"}
    return rest_old == rest_new and new["max_new_tokens"] >= old["max_new_tokens"]


def extendable(out_dir: Path, meta: dict) -> Path | None:
    """Сохранённый прогон (meta.json или незаконченный), отличающийся только бо́льшим лимитом.

    Такой прогон не пересэмплируется: обрезанные ответы дописываются до нового лимита.
    """
    for name in ("meta.json", PARTIAL_META):
        path = out_dir / name
        if not path.exists():
            continue
        saved = _read_meta(path)
        changed = changed_keys(path, meta)
        ok = bool(changed) and all(
            key in ("sampling", "greedy") and longer_only(saved.get(key), meta[key])
            for key in changed
        )
        return path if ok else None
    return None


def extend_pass(
    engine: Any,
    grader: Any,
    problems: list[Problem],
    prompts: list[str],
    sampling: Any,
    path: Path,
    chunk_size: int,
) -> None:
    """Дописать обрезанные ответы прохода до ``sampling.max_new_tokens`` порциями.

    Порции пишутся в ``*.extending.jsonl``, после всех — заменяют ``path``. Упавшее
    дописывание продолжается с первой недописанной порции; повторный запуск по уже
    дописанному файлу ничего не генерирует.
    """
    prompt_of = {p.id: prompt for p, prompt in zip(problems, prompts, strict=True)}
    records = read_jsonl(path)
    out = path.with_name(f"{path.stem}.extending.jsonl")
    out.touch()
    done = complete_problem_ids(out)
    if done != [r.problem.id for r in records[: len(done)]]:
        out.write_text("", encoding="utf-8")
        done = []
    for start in range(len(done), len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        num = engine.extend(chunk, [prompt_of[r.problem.id] for r in chunk], sampling)
        grader.grade_all(chunk)
        write_jsonl(out, chunk, append=True)
        completions = [c for r in chunk for c in r.completions]
        log.info(
            "%s: дописано задач %d/%d, ответов дописывали %d, обрезано теперь %d, точность %.3f",
            path.name,
            min(start + chunk_size, len(records)),
            len(records),
            num,
            sum(c.finish_reason == "length" for c in completions),
            sum(c.correct for c in completions) / max(1, len(completions)),
        )
    out.replace(path)


def is_done(out_dir: Path, meta: dict, files: list[str]) -> bool:
    """Прогон уже есть: meta.json (пишется последним) и все файлы, параметры те же."""
    meta_path = out_dir / "meta.json"
    if not meta_path.exists() or not all((out_dir / f).exists() for f in files):
        return False
    changed = changed_keys(meta_path, meta)
    if changed:
        log.warning("В %s прогон с другими %s — перезапускаю", out_dir, ", ".join(changed))
        return False
    return True


def partial_path(path: Path) -> Path:
    """Файл, в который пишутся порции прохода: samples.jsonl → samples.partial.jsonl."""
    return path.with_name(f"{path.stem}.partial.jsonl")


def prepare_run(out_dir: Path, meta: dict, files: list[str], resume: bool) -> None:
    """Оставить незаконченный прогон с теми же параметрами, иначе убрать следы прошлого."""
    partial_meta = out_dir / PARTIAL_META
    if resume and partial_meta.exists() and not changed_keys(partial_meta, meta):
        log.info("Продолжаю незаконченный прогон в %s", out_dir)
        return
    for name in files:
        (out_dir / name).unlink(missing_ok=True)
        partial_path(out_dir / name).unlink(missing_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)
    partial_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def run_pass(
    engine: Any,
    grader: Any,
    problems: list[Problem],
    prompts: list[str],
    sampling: Any,
    path: Path,
    chunk_size: int,
) -> None:
    """Один проход генерации порциями: сэмплы и logprobs не копятся в памяти.

    vLLM держит logprobs каждого токена до конца ``generate``, у ризонеров это десятки GB.
    Порция дописывается в ``*.partial.jsonl``, готовый проход переименовывается в ``path``.
    """
    partial = partial_path(path)
    partial.touch()
    done = complete_problem_ids(partial)
    if done != [p.id for p in problems[: len(done)]]:
        log.warning("%s не соответствует задачам — начинаю проход заново", partial)
        partial.write_text("", encoding="utf-8")
        done = []
    for start in range(len(done), len(problems), chunk_size):
        end = start + chunk_size
        records = engine.generate(problems[start:end], prompts[start:end], sampling)
        grader.grade_all(records)
        write_jsonl(partial, records, append=True)
        num_samples = sum(len(r.completions) for r in records)
        accuracy = sum(r.num_correct for r in records) / num_samples
        log.info(
            "%s: задач %d/%d, n=%d, точность порции %.3f",
            path.name,
            min(end, len(problems)),
            len(problems),
            sampling.n,
            accuracy,
        )
    partial.replace(path)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/sample")
def main(cfg: DictConfig) -> None:
    """Сгенерировать сэмплы по конфигу."""
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    benchmark = instantiate(cfg.benchmark)
    prompt = instantiate(cfg.model.prompt)  # у каждой модели свой; смена: prompt@model.prompt=...
    grader = instantiate(cfg.grader)
    problems = benchmark.load()
    meta = run_meta(cfg, len(problems))
    files = ["samples.jsonl"] + (["greedy.jsonl"] if cfg.get("greedy") is not None else [])
    # Прогон с меньшим лимитом длины не пересэмплируем, а дописываем обрезанные ответы
    saved = extendable(out_dir, meta) if cfg.skip_done else None
    if saved is None:
        if cfg.skip_done and is_done(out_dir, meta, files):
            log.info("Модель %s уже готова в %s — пропускаю", cfg.model.name, out_dir)
            return
        prepare_run(out_dir, meta, files, resume=cfg.skip_done)
    else:
        log.info("В %s прогон с меньшим лимитом длины — дописываю обрезанные ответы", out_dir)

    # Веса качаем сами по шаблонам (без дублей) и отдаём vLLM локальный путь;
    # weights.cleanup=true — удалить модель из кэша после прогона (мало диска)
    with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
        engine = instantiate(cfg.engine, model=weights)
        prompts = prompt.build_all([p.prompt_text for p in problems], engine.tokenizer)
        log.info(
            "Модель %s, задач: %d, пример промпта:\n%s", cfg.model.name, len(problems), prompts[0]
        )

        passes = {"samples.jsonl": instantiate(cfg.sampling)}
        if cfg.get("greedy") is not None:
            passes["greedy.jsonl"] = instantiate(cfg.greedy)
        if saved is not None:
            for filename, sampling in passes.items():
                for path in (out_dir / filename, partial_path(out_dir / filename)):
                    if path.exists():
                        extend_pass(
                            engine, grader, problems, prompts, sampling, path, cfg.chunk_size
                        )
            if saved.name == PARTIAL_META:  # незаконченный прогон продолжится с новым лимитом
                saved.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
        for filename, sampling in passes.items():
            if (out_dir / filename).exists():  # после prepare_run — проход этого же прогона
                log.info("%s уже готов", filename)
                continue
            run_pass(
                engine, grader, problems, prompts, sampling, out_dir / filename, cfg.chunk_size
            )

    meta = {"git_commit": git_commit(), **meta}
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / PARTIAL_META).unlink(missing_ok=True)
    log.info("Сэмплы сохранены в %s", out_dir)


if __name__ == "__main__":
    main()
