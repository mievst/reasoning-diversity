"""Один проход E1 с проверяемыми контролями и готовой выборкой."""

import json
import logging
from dataclasses import asdict
from functools import partial
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.replay.controls import verify_control, verify_panel
from reasoning_diversity.replay.pairs import load_pairs
from reasoning_diversity.replay.structured import (
    PLAN_SCHEMA,
    READER_SCHEMA,
    plan_steps,
    profile,
    score_answer,
)

log = logging.getLogger(__name__)


def panel_jobs(root: Path, families: dict, pilot: set[str]) -> tuple[list[dict], list[dict]]:
    """Зафиксировать пары с полными вариантами и разметкой RPD."""
    panel, excluded = [], []
    seen = set()
    for paths in sorted(root.rglob("paraphrases.jsonl")):
        source = paths.parent
        for pair in load_pairs(source, None, with_steps=True):
            case_id = f"{source.relative_to(root).as_posix()}:{pair.group}"
            if case_id in seen:
                raise ValueError(f"Повтор пары {case_id}")
            seen.add(case_id)
            reason = None
            if pair.group in pilot:
                reason = "pilot"
            elif not pair.steps or not all(pair.steps.values()):
                reason = "missing_rpd_steps"
            elif pair.group not in families:
                reason = "missing_verified_variants"
            if reason is not None:
                excluded.append({"case_id": case_id, "group": pair.group, "reason": reason})
                continue
            panel.append(
                {
                    **asdict(pair),
                    "case_id": case_id,
                    "source_run": str(source),
                    "variants": families[pair.group],
                }
            )
    if not panel:
        raise ValueError(f"В {root} нет пригодных пар для E1")
    missing = set(families) - {case["group"] for case in panel}
    if missing:
        raise ValueError(f"В входных данных не нашлись ключи панели: {sorted(missing)}")
    return panel, excluded


def load_completed(path: Path) -> dict[str, dict]:
    """Убрать только оборванный хвост файла при продолжении запуска."""
    if not path.exists():
        return {}
    completed = {}
    with path.open("rb+") as file:
        while line := file.readline():
            if not line.endswith(b"\n"):
                file.seek(-len(line), 1)
                file.truncate()
                break
            row = json.loads(line)
            key = row["case_id"]
            if key in completed:
                raise ValueError(f"Дубликат {key} в {path}")
            completed[key] = row
    return completed


def write_selection(path: Path, value: dict) -> None:
    """При продолжении использовать те же самые тексты, варианты и настройки."""
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if path.exists():
        if path.read_text(encoding="utf-8").strip() != serialized:
            raise ValueError(f"Входы прогона изменились. Выберите новую папку вместо {path.parent}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(serialized + "\n", encoding="utf-8")
    temporary.replace(path)


def read_plans(
    plans: dict, variants: dict, prompts: dict, generate, sampling, grader, evidence: dict
) -> dict:
    """Применить планы к одинаковым вариантам одним батчем."""
    requests, keys = [], []
    for label, steps in plans.items():
        for variant, task in variants.items():
            template = prompts["control"] if label == "none" else prompts["replay"]
            requests.append(
                template.format(
                    plan=json.dumps(steps, ensure_ascii=False),
                    problem=task["question"],
                    evidence=evidence.get(label, ""),
                )
            )
            keys.append((label, variant, task["answer"], [step["id"] for step in steps]))
    cells = {}
    if not requests:
        return cells
    for key, completions in zip(
        keys, generate(requests, sampling, json_schema=READER_SCHEMA), strict=True
    ):
        label, variant, gold, step_ids = key
        if len(completions) != sampling.n:
            raise ValueError(f"{label}/{variant}: неполная группа ответов")
        cells.setdefault(label, {})[variant] = [
            score_answer(answer, sampling, step_ids, gold, grader) for answer in completions
        ]
    return cells


def run_control(group: str, control: dict, prompts: dict, generate, sampling, grader) -> dict:
    """Отдельно разметить ответы с математическим свидетельством."""
    plans = {
        key: [{"id": "s1", "operation": rule["operation"], "condition": rule["condition"]}]
        for key, rule in control["plans"].items()
    }
    evidence = {key: rule["evidence"] for key, rule in control["plans"].items()}
    cells = read_plans(
        {**plans, "none": []}, control["variants"], prompts, generate, sampling, grader, evidence
    )
    for label in plans:
        for variant, attempts in cells[label].items():
            for attempt in attempts:
                attempt["verification"] = verify_control(
                    attempt, group, label, control["variants"][variant]["parameter"]
                )
    return {"case_id": f"control:{group}", "group": group, **control, "cells": cells}


def run_pair(
    case: dict, prompts: dict, generate, extraction, sampling, grader, checks: dict
) -> dict:
    """Сохранить происхождение плана, ответы и подсчёты VGRD."""
    queries = [
        prompts["plan"].format(problem=case["question"], solution=text)
        for text in case["texts"].values()
    ]
    extracted = {
        label: attempts[0]
        for label, attempts in zip(
            case["texts"], generate(queries, extraction, json_schema=PLAN_SCHEMA), strict=True
        )
    }
    plans = {label: plan_steps(answer, extraction) for label, answer in extracted.items()}
    rules = {}
    if checks:
        for label, ref in zip(("a", "b"), case["refs"], strict=True):
            rules[label] = rules[f"{label}p"] = checks["plans"][ref[0]]
    cells = read_plans(
        {label: steps for label, steps in plans.items() if steps},
        case["variants"],
        prompts,
        generate,
        sampling,
        grader,
        {label: rule["evidence"] for label, rule in rules.items()},
    )
    if checks:
        for label, variants in cells.items():
            for variant, attempts in variants.items():
                for attempt in attempts:
                    attempt["verified_success"] = verify_panel(
                        attempt,
                        case["group"],
                        rules[label]["method"],
                        checks["parameters"][variant],
                    )
    return {
        "case_id": case["case_id"],
        "group": case["group"],
        "source_run": case["source_run"],
        "refs": case["refs"],
        "plans": plans,
        "plan_responses": {label: asdict(answer) for label, answer in extracted.items()},
        "cells": cells,
        "answer_only": profile(cells, "correct"),
        "reported_applied": profile(cells, "applied_and_correct"),
        "verified_steps": profile(cells, "verified_success") if checks else None,
    }


def task_mapping(config: DictConfig) -> dict[str, dict]:
    """Проверить формат секции с условиями или правилами по ID задачи."""
    data = OmegaConf.to_container(config, resolve=True)
    if not isinstance(data, dict):
        raise ValueError("Ожидается словарь задач")
    result = {}
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            raise ValueError(f"Некорректный ID или параметры задачи {key!r}")
        result[key] = value
    return result


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/e1_full")
def main(cfg: DictConfig) -> None:
    """Собрать панель, проверить эталоны и выполнить все попытки reader."""
    if cfg.run_dir is None or cfg.trials < 2:
        raise ValueError("Для E1 нужны run_dir и минимум две попытки")
    families = task_mapping(cfg.panel_families)
    controls = task_mapping(cfg.controls)
    checks = task_mapping(cfg.panel_checks)
    panel, excluded = panel_jobs(Path(cfg.run_dir), families, set(cfg.pilot_groups))
    for case in panel:
        check = checks.get(case["group"])
        if check is not None and (
            {key for key, _ in case["refs"]} != set(check["plans"])
            or case["variants"].keys() != check["parameters"].keys()
        ):
            raise ValueError(f"{case['case_id']}: проверка шагов не совпадает с панелью")
    grader = instantiate(cfg.grader)
    for group, family in [
        *families.items(),
        *((key, c["variants"]) for key, c in controls.items()),
    ]:
        if len(family) != 2:
            raise ValueError(f"{group}: нужны ровно два варианта")
        for variant, task in family.items():
            answer = task["answer"]
            if not grader.grade(rf"\boxed{{{answer}}}", answer)[1]:
                raise ValueError(f"{group}/{variant}: MathVerify не читает эталон {answer!r}")
    log.info(
        "Сравнение: %d пар, %d пропущено, %d ответов reader плюс %d на контролях",
        len(panel),
        len(excluded),
        len(panel) * 8 * cfg.trials,
        sum(2 * (len(c["plans"]) + 1) * cfg.trials for c in controls.values()),
    )
    if cfg.dry_run:
        log.info("Dry-run проверил состав панели и читаемость эталонов для MathVerify.")
        return

    output = Path(HydraConfig.get().runtime.output_dir)
    write_selection(
        output / "panel.json",
        {
            "panel": panel,
            "excluded": excluded,
            "controls": controls,
            "panel_checks": checks,
            "full_context": cfg.full_context,
            "settings": {
                key: OmegaConf.to_container(cfg[key], resolve=True)
                for key in ("engine", "plan_sampling", "replay_sampling", "prompts", "grader")
            },
        },
    )
    raw = output / "replay.jsonl"
    completed = load_completed(raw)
    missing_controls = [key for key in controls if f"control:{key}" not in completed]
    pending = [case for case in panel if case["case_id"] not in completed]
    if not missing_controls and not pending:
        log.info("Все ответы уже сохранены в %s", raw)
        return

    engine = instantiate(cfg.engine)
    generate = partial(engine.chat_samples, full_context=cfg.full_context)
    extraction = instantiate(cfg.plan_sampling)
    sampling = instantiate(cfg.replay_sampling)
    prompts = dict(cfg.prompts)
    with raw.open("a", encoding="utf-8", newline="\n") as stream:
        for key in missing_controls:
            row = run_control(key, controls[key], prompts, generate, sampling, grader)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            completed[row["case_id"]] = row
        if not any(
            attempt["structure_ok"]
            and attempt["json"]["steps"]
            and bool(attempt["response"].partition("</think>")[0].strip())
            for row in completed.values()
            if row["case_id"].startswith("control:")
            for variants in row["cells"].values()
            for attempts in variants.values()
            for attempt in attempts
        ):
            raise RuntimeError(
                f"Контроли не показали thinking с последующим JSON. Сырые ответы: {raw}"
            )
        for case in pending:
            row = run_pair(
                case,
                prompts,
                generate,
                extraction,
                sampling,
                grader,
                checks.get(case["group"], {}),
            )
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            log.info("Сохранена пара %s", row["case_id"])


if __name__ == "__main__":
    main()
