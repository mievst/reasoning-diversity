"""E1 на готовых решениях и парафразах, с одним фиксированным reader."""

import json
import logging
from functools import partial
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.replay.pairs import load_pairs
from reasoning_diversity.replay.reader import replay_pair, replay_plans

log = logging.getLogger(__name__)


def log_audit(result: dict) -> None:
    """Показать в терминале результаты ячеек без чтения длинных ответов."""
    for label, variants in result["cells"].items():
        for variant, cell in variants.items():
            if "reported_status" not in cell:
                continue
            counts = ", ".join(
                f"{status}={cell['reported_status'].count(status)}"
                for status in ("applied", "inapplicable", "unsure", "missing")
            )
            expected = result.get("expected", {}).get(label, {}).get(variant, "—")
            log.info(
                "%s | %s | %s: correct=%d/%d, applied_and_correct=%d/%d, %s (expected=%s)",
                result["mode"],
                label,
                variant,
                sum(cell["correct"]),
                len(cell["correct"]),
                sum(cell["applied_and_correct"]),
                len(cell["applied_and_correct"]),
                counts,
                expected,
            )


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/replay")
def main(cfg: DictConfig) -> None:
    """Проверить доступные пары или выполнить replay в отдельной папке прогона."""
    if cfg.trials < 1:
        raise ValueError("trials должно быть положительным")
    families = {
        group: {name: dict(variant) for name, variant in variants.items()}
        for group, variants in cfg.families.items()
    }
    for group, variants in families.items():
        if not variants or "original" in variants:
            raise ValueError(f"{group}: задайте варианты, original добавляется из сэмплов")
        for variant in variants.values():
            if (
                not isinstance(variant["answer"], str)
                or not variant["answer"]
                or not variant["question"]
            ):
                raise ValueError(f"{group}: нужны условие и строковый эталон")
    if cfg.mode not in {"both", "manual", "extracted"}:
        raise ValueError("mode допускает both, manual или extracted")
    manual = cfg.get("manual_plans") if cfg.mode != "extracted" else None
    if cfg.mode != "extracted":
        if manual is None:
            raise ValueError("Для ручного режима нужны manual_plans")
        if set(manual) != set(families):
            raise ValueError("Для диагностического прогона нужны ручные планы на каждую задачу")
        for group, entries in manual.items():
            if not entries or "control" in entries:
                raise ValueError(f"{group}: нужны ручные планы, имя control зарезервировано")
            for label, entry in entries.items():
                if not entry.text.strip() or set(entry.expected) != set(families[group]):
                    raise ValueError(f"{group}/{label}: нужен план и статус для каждого варианта")
                if set(entry.expected.values()) - {"applied", "inapplicable"}:
                    raise ValueError(
                        f"{group}/{label}: expected допускает applied или inapplicable"
                    )
    jobs = []
    if cfg.mode != "manual":
        if cfg.run_dir is None:
            raise ValueError("Для извлечения планов укажите run_dir")
        root = Path(cfg.run_dir)
        for path in sorted(root.rglob("paraphrases.jsonl")):
            run = path.parent
            pairs = load_pairs(run, set(families))
            log.info("%s: %d полных пар", run, len(pairs))
            jobs.extend((run, pair) for pair in pairs)
        if not jobs:
            raise ValueError(f"Нет полных пар для {list(families)} в {root}")
    reader_cells = sum(
        len(entries) * len(families[group]) for group, entries in (manual or {}).items()
    )
    extractor_cells = sum(
        (len(pair.texts) + int(cfg.include_control))
        * (len(families[pair.group]) + int(cfg.include_original))
        for _, pair in jobs
    )
    if cfg.audit:
        log.info(
            "Reader с ручными планами: %d ответов. Reader с извлечёнными планами: до %d ответов",
            reader_cells * cfg.trials,
            extractor_cells * cfg.trials,
        )
    log.info(
        "Извлекаемых планов: %d. Верхняя оценка ответов reader: %d",
        sum(len(pair.texts) for _, pair in jobs),
        (reader_cells + extractor_cells) * cfg.trials,
    )
    if cfg.full_context:
        log.info(
            "Экстрактор и reader используют остаток окна в %d токенов", cfg.engine.max_model_len
        )
    if cfg.dry_run:
        return
    engine = instantiate(cfg.engine)
    generate = partial(engine.chat_samples, full_context=cfg.full_context)
    grader = instantiate(cfg.grader)
    plan_sampling, replay_sampling = (
        instantiate(cfg.plan_sampling),
        instantiate(cfg.replay_sampling),
    )
    out = Path(HydraConfig.get().runtime.output_dir)
    prompts = dict(cfg.prompts)
    stem = f"replay_{cfg.mode}" if cfg.audit and cfg.mode != "both" else "replay"
    temporary = out / f"{stem}.partial.jsonl"
    with temporary.open("x", encoding="utf-8") as f:
        if manual is not None:
            for group, entries in manual.items():
                plans = {label: entry.text for label, entry in entries.items()}
                variants = families[group]
                result = {
                    "mode": "manual_reader",
                    "group": group,
                    "plans": plans,
                    "expected": {label: dict(entry.expected) for label, entry in entries.items()},
                    "variants": variants,
                    "cells": replay_plans(
                        plans,
                        variants,
                        prompts,
                        generate,
                        replay_sampling,
                        grader,
                        audit=True,
                    ),
                }
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                log_audit(result)
        for run, pair in jobs:
            result = replay_pair(
                pair,
                families[pair.group],
                prompts,
                generate,
                plan_sampling,
                replay_sampling,
                grader,
                audit=cfg.audit,
                include_original=cfg.include_original,
                include_control=cfg.include_control,
            )
            result["source_run"] = str(run)
            if cfg.audit:
                result["mode"] = "extracted_plans"
                result["metrics_basis"] = "applied_and_correct"
                log.info("%s | %s", run, pair.refs)
                for label in sorted(set(result["plans"]) - result["cells"].keys()):
                    log.info("План %s не извлечён", label)
                log_audit(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
    temporary.replace(out / f"{stem}.jsonl")


if __name__ == "__main__":
    main()
