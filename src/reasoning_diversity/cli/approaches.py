"""Concordance мер разнообразия на наборах решений с известным числом подходов.

Сэмплы — rd-sample на benchmark=approaches (решения по планам подходов, Lee et al.,
EMNLP 2026); для RPD и кодовых мер — разметка rd-steps всех сэмплов (annotate=all).
Протокол — в ``approaches.py``.

Пример:
    uv run rd-sample experiment=approaches
    uv run rd-steps run_dir=experiments/<sweep> annotate=all
    uv run rd-approaches run_dir=experiments/<sweep>
    uv run rd-approaches run_dir=... concordance.k=8 concordance.tiers=[1,2]
    uv run rd-approaches run_dir=... '~metrics.rpd_score' '~metrics.rpd_mean'   # без GPU-мер

Пишет в папку прогона (или ``out_dir``) concordance.csv (сводка по мерам и уровням),
concordance_per_problem.parquet и concordance.json (сколько задач и решений вошло).
"""

import json
import logging
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.analysis.paraphrases import evaluate
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.evaluate import load_run
from reasoning_diversity.records import ANNOTATIONS, attach_annotations

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/approaches")
def main(cfg: DictConfig) -> None:
    """Посчитать concordance для прогона или всех прогонов внутри папки."""
    runs = sorted(p.parent for p in Path(cfg.run_dir).rglob("samples.jsonl"))
    if not runs:
        raise FileNotFoundError(f"в {cfg.run_dir} нет samples.jsonl")
    concordance = instantiate(cfg.concordance)
    grader = instantiate(cfg.grader) if cfg.get("grader") is not None else None
    root, out_root = Path(cfg.run_dir), Path(cfg.out_dir)
    artifact = (
        cfg.code_protocol.paraphrases_file if cfg.paraphrase else cfg.code_protocol.annotation_file
    )
    for run_dir in runs:
        path = run_dir / artifact
        if (cfg.paraphrase or artifact != ANNOTATIONS["code"]) and not path.is_file():
            if cfg.paraphrase and cfg.code_protocol.source_paraphrases is None:
                log.warning("%s: нет %s, сначала запустите rd-steps", run_dir, artifact)
                continue
            raise FileNotFoundError(f"сначала запустите rd-steps: нет {path}")
        # Меры заново на каждый прогон: у энкодеров кэш эмбеддингов по тексту
        metrics = list(instantiate(cfg.metrics).values())
        records = load_run(run_dir, None if cfg.paraphrase else grader)
        out_dir = out_root / run_dir.relative_to(root)
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.paraphrase:
            table, summary = evaluate(path, records, metrics, concordance)
            table.to_csv(out_dir / "paraphrase_per_problem.csv", index=False)
            summary.to_csv(out_dir / "paraphrase_metrics.csv", index=False)
            log.info("%s:\n%s", run_dir.name, summary.round(3).to_string(index=False))
            continue
        if artifact != ANNOTATIONS["code"]:
            attach_annotations(path, records, "code")
        table, summary, info = concordance.run(metrics, records)
        table.to_parquet(out_dir / "concordance_per_problem.parquet", index=False)
        summary.to_csv(out_dir / "concordance.csv", index=False)
        (out_dir / "concordance.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        log.info("%s:\n%s", run_dir.name, summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
