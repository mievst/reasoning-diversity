"""Парный отчёт VGRD и RPD на зафиксированной панели E1."""

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.metrics.rpd import rpd_distance
from reasoning_diversity.metrics.verifier_grounded import compare_distances

log = logging.getLogger(__name__)
LABELS = ("a", "b", "ap", "bp")
BASES = ("answer_only", "reported_applied", "verified_steps")


def evaluate_rpd(panel: list[dict], encoder) -> dict:
    """Переиспользовать сохранённые шаги и симметричное расстояние RPD."""
    texts = list(
        dict.fromkeys(step for case in panel for label in LABELS for step in case["steps"][label])
    )
    embeddings = dict(zip(texts, encoder.encode(texts), strict=True))
    result = {}
    for case in panel:
        a, b, ap, bp = (
            np.stack([embeddings[step] for step in case["steps"][label]]) for label in LABELS
        )
        result[case["case_id"]] = compare_distances(
            rpd_distance(a, ap, tie="mean"),
            rpd_distance(b, bp, tie="mean"),
            rpd_distance(a, b, tie="mean"),
            rpd_distance(ap, bp, tie="mean"),
        )
    return result


def paired_summary(rows: list[dict], basis: str, repetitions: int, seed: int) -> dict:
    """Сравнить усреднённые по задачам баллы на одном подмножестве."""
    grouped = defaultdict(list)
    for row in rows:
        if row[basis] is not None:
            grouped[row["group"]].append(
                (
                    row[basis]["comparison"]["concordance"],
                    row["rpd"]["concordance"],
                )
            )
    if not grouped:
        return {"tasks": 0, "pairs": 0}
    observations = np.array(
        [tuple(mean(col) for col in zip(*group, strict=True)) for group in grouped.values()]
    )
    n = len(observations)
    indexes = np.random.default_rng(seed).integers(n, size=(repetitions, n))
    samples = observations[indexes].mean(axis=1)
    diff = observations[:, 0] - observations[:, 1]
    estimates = (observations[:, 0], observations[:, 1], diff)
    distributions = (samples[:, 0], samples[:, 1], samples[:, 0] - samples[:, 1])
    return {
        "tasks": n,
        "pairs": sum(map(len, grouped.values())),
        "higher_equal_lower": [
            int((diff > 0).sum()),
            int((diff == 0).sum()),
            int((diff < 0).sum()),
        ],
        **{
            name: {
                "mean": float(values.mean()),
                "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist() if n >= 2 else None,
            }
            for name, values, bootstrap in zip(
                ("vgrd", "rpd", "vgrd_minus_rpd"), estimates, distributions, strict=True
            )
        },
    }


def summarize_controls(rows: list[dict]) -> list[dict]:
    """Показать применимость, свидетельства и точность для каждого контроля."""
    return [
        {
            "group": row["group"],
            "plan": plan,
            "variant": variant,
            "expected": row["plans"].get(plan, {}).get("expected", {}).get(variant),
            "attempts": len(attempts),
            "correct": sum(attempt["correct"] for attempt in attempts),
            "verification": dict(
                Counter(attempt.get("verification", "none") for attempt in attempts)
            ),
            "finish_reason": dict(Counter(str(attempt["finish_reason"]) for attempt in attempts)),
        }
        for row in rows
        for plan, variants in row["cells"].items()
        for variant, attempts in variants.items()
    ]


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/e1_report")
def main(cfg: DictConfig) -> None:
    """Посчитать базовый уровень и сохранить проверяемый отчёт E1."""
    output = Path(cfg.exp_dir)
    if cfg.bootstrap_repetitions < 1:
        raise ValueError("bootstrap_repetitions должно быть положительным")
    selection = json.loads((output / "panel.json").read_text(encoding="utf-8"))
    with (output / "replay.jsonl").open(encoding="utf-8") as stream:
        replay = {row["case_id"]: row for row in map(json.loads, stream)}
    panel = selection["panel"]
    missing = {case["case_id"] for case in panel} - replay.keys()
    if missing:
        raise ValueError(f"Незаконченный replay. Отсутствуют {sorted(missing)}")
    encoder = instantiate(cfg.encoder)
    rpd = evaluate_rpd(panel, encoder)
    rows = [
        {
            "case_id": case["case_id"],
            "group": case["group"],
            "source_run": case["source_run"],
            "refs": case["refs"],
            "rpd": rpd[case["case_id"]],
            "answer_only": replay[case["case_id"]]["answer_only"],
            "reported_applied": replay[case["case_id"]]["reported_applied"],
            "verified_steps": replay[case["case_id"]].get("verified_steps"),
        }
        for case in panel
    ]
    for row in rows:
        row["vgrd_minus_rpd"] = {
            basis: row[basis]["comparison"]["concordance"] - row["rpd"]["concordance"]
            for basis in BASES
            if row[basis] is not None
        }
    with (output / "rpd_comparison.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "panel_pairs": len(rows),
        "panel_tasks": len({row["group"] for row in rows}),
        "excluded": dict(Counter(case["reason"] for case in selection["excluded"])),
        "rpd_encoder": encoder.model_name,
        "bootstrap_repetitions": cfg.bootstrap_repetitions,
        "bootstrap_seed": cfg.seed,
        "by_basis": {
            basis: paired_summary(rows, basis, cfg.bootstrap_repetitions, cfg.seed)
            for basis in BASES
        },
        "panel_groups_with_step_checks": sorted(selection.get("panel_checks", {})),
        "incomplete_vgrd": [row["case_id"] for row in rows if row["answer_only"] is None],
        "controls": summarize_controls(
            [row for key, row in replay.items() if key.startswith("control:")]
        ),
        "reader": {
            "attempts": sum(
                len(attempts)
                for case in panel
                for variants in replay[case["case_id"]]["cells"].values()
                for attempts in variants.values()
            ),
            "diagnostics": dict(
                Counter(
                    (str(attempt["finish_reason"]) + "/" + str(attempt["structure_ok"]))
                    for case in panel
                    for variants in replay[case["case_id"]]["cells"].values()
                    for attempts in variants.values()
                    for attempt in attempts
                )
            ),
        },
    }
    destination = output / "e1_summary.json"
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log.info("Отчёт E1: %s", destination)


if __name__ == "__main__":
    main()
