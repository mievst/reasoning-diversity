"""Шаг 1 (GPU): сгенерировать сэмплы и проверить ответы → samples.jsonl (+ greedy.jsonl).

Примеры:
    uv run rd-sample                                        # дефолты из configs/sample.yaml
    uv run rd-sample model=qwen2.5_math_1.5b benchmark.limit=20 sampling.n=8
    uv run rd-sample model=qwen2.5_math_1.5b greedy=enabled      # + жадный проход для Potential@k
    uv run rd-sample experiment=dapo_debug                  # sweep по моделям из эксперимента
    uv run rd-sample experiment=dapo_zoo weights.cleanup=true   # мало диска: удалять модель после
"""

import json
import logging
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.records import write_jsonl
from reasoning_diversity.utils import git_commit
from reasoning_diversity.weights import model_weights

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="sample")
def main(cfg: DictConfig) -> None:
    """Сгенерировать сэмплы по конфигу."""
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    benchmark = instantiate(cfg.benchmark)
    prompt = instantiate(cfg.model.prompt)  # у каждой модели свой; смена: prompt@model.prompt=...
    grader = instantiate(cfg.grader)
    problems = benchmark.load()

    # Веса качаем сами по шаблонам (без дублей) и отдаём vLLM локальный путь;
    # weights.cleanup=true — удалить модель из кэша после прогона (мало диска)
    with model_weights(cfg.model.name_or_path, **cfg.weights) as weights:
        engine = instantiate(cfg.engine, model=weights)
        prompts = prompt.build_all([p.question for p in problems], engine.tokenizer)
        log.info(
            "Модель %s, задач: %d, пример промпта:\n%s", cfg.model.name, len(problems), prompts[0]
        )

        passes = {"samples.jsonl": instantiate(cfg.sampling)}
        if cfg.get("greedy") is not None:
            passes["greedy.jsonl"] = instantiate(cfg.greedy)
        for filename, sampling in passes.items():
            records = engine.generate(problems, prompts, sampling)
            grader.grade_all(records)
            write_jsonl(out_dir / filename, records)
            num_samples = sum(len(r.completions) for r in records)
            accuracy = sum(r.num_correct for r in records) / num_samples
            log.info("%s: n=%d, точность %.3f", filename, sampling.n, accuracy)

    meta = {
        "git_commit": git_commit(),
        "model": cfg.model.name,
        "model_path": cfg.model.name_or_path,
        "family": cfg.model.get("family"),
        "stage": cfg.model.get("stage"),
        "benchmark": cfg.benchmark.name,
        "num_problems": len(problems),
        "sampling": OmegaConf.to_container(cfg.sampling, resolve=True),
        "logprobs_mode": cfg.engine.get("logprobs_mode"),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("Сэмплы сохранены в %s", out_dir)


if __name__ == "__main__":
    main()
