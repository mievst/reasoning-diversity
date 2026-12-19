"""Ретроспективный пересчёт E1 по компактным данным без текстов и весов моделей."""

import json
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.metrics.ngram import pairwise_ngram_diversity
from reasoning_diversity.metrics.verifier_grounded import compare_distances, coverage_at_2
from reasoning_diversity.records import attach_steps, read_jsonl
from reasoning_diversity.replay.structured import profile

PAIRS = (("a", "ap"), ("b", "bp"), ("a", "b"), ("ap", "bp"))
METRICS = (("text", 1), ("text", 2), ("steps", 1))


def lexical(texts: dict, n: int) -> float:
    """Сравнить четыре расстояния Жаккара по одинаковой схеме."""
    distances = [pairwise_ngram_diversity([texts[a], texts[b]], n) for a, b in PAIRS]
    return compare_distances(*distances)["concordance"]


def alternatives(case: dict, samples: dict) -> dict | None:
    """Заменить парафразы другими верными ответами на те же два промпта."""
    choices = []
    for key, index in case["refs"]:
        choices.append(
            [
                c
                for i, c in enumerate(samples[key].completions)
                if i != index and c.correct and c.finish_reason != "length" and c.steps
            ]
        )
    if not all(choices):
        return None
    result = {"pairs": len(choices[0]) * len(choices[1])}
    for field, n in METRICS:
        steps = field == "steps"
        texts = {k: " ".join(v) for k, v in case["steps"].items()} if steps else case["texts"]
        values = []
        for a, b in product(*choices):
            ap, bp = (" ".join(x.steps) if steps else x.text for x in (a, b))
            values.append(lexical({**texts, "ap": ap, "bp": bp}, n))
        result[f"{field}{n}"] = mean(values)
    return result


def extract(root: Path) -> list[dict]:
    """Оставить метки успехов и расстояния, удалить тексты и пути."""
    panel = json.loads((root / "panel.json").read_text(encoding="utf-8"))["panel"]

    def indexed(name: str) -> dict:
        with (root / name).open(encoding="utf-8") as stream:
            rows = list(map(json.loads, stream))
        by_id = {r["case_id"]: r for r in rows}
        if len(by_id) != len(rows):
            raise ValueError(f"Повтор case_id в {name}")
        return by_id

    replay = indexed("replay.jsonl")
    report = indexed("rpd_comparison.jsonl")
    samples = {}
    data = []
    for case in panel:
        key = case["case_id"]
        row = replay[key]
        if case["refs"] != row["refs"] or case["refs"] != report[key]["refs"]:
            raise ValueError(f"Разные исходные решения для {key}")
        if row["answer_only"] is None:
            continue
        source = Path(case["source_run"])
        if source not in samples:
            records = read_jsonl(source / "samples.jsonl")
            attach_steps(source / "steps.jsonl", records)
            samples[source] = {r.problem.id: r for r in records}
        steps = {k: " ".join(v) for k, v in case["steps"].items()}
        data.append(
            {
                "case_id": key,
                "refs": case["refs"],
                "correct": {
                    k: {v: [int(a["correct"]) for a in attempts] for v, attempts in vs.items()}
                    for k, vs in row["cells"].items()
                },
                "rpd": [
                    report[key]["rpd"][k]
                    for k in ("within_a", "within_b", "between_originals", "between_paraphrases")
                ],
                **{
                    f"{field}{n}": lexical(steps if field == "steps" else case["texts"], n)
                    for field, n in METRICS
                },
                "alternative": alternatives(case, samples[source]),
            }
        )
    return data


def split_gain(bits: dict, a: str, b: str) -> float:
    """Выбрать повтор на двух индексах, оценить смесь и повтор на остальных двух."""

    def coverage(indices: tuple) -> dict:
        cells = {
            k: {v: {"correct": [bits[k][v][i] for i in indices]} for v in ("v1", "v2")}
            for k in (a, b)
        }
        result = coverage_at_2(cells, a, b)
        if result is None:
            raise ValueError("Неполные попытки")
        return result

    gains = []
    for train in combinations(range(4), 2):
        fit = coverage(train)
        test = coverage(tuple(i for i in range(4) if i not in train))
        best = max(fit["aa"], fit["bb"])
        baseline = mean(test[k] for k in ("aa", "bb") if fit[k] == best)
        gains.append(test["ab"] - baseline)
    return mean(gains)


def summarize(data: list[dict]) -> dict:
    """Посчитать парные разности и интервалы, пересэмплируя задачи целиком."""
    groups = {row["case_id"].rsplit(":", 1)[-1] for row in data}
    if not data or len(groups) != len(data):
        raise ValueError("Нужна одна строка на каждую задачу")
    scores = []
    for row in data:
        bits = row["correct"]
        if set(bits) != {"a", "b", "ap", "bp"} or any(
            set(vs) != {"v1", "v2"} or any(len(t) != 4 or not set(t) <= {0, 1} for t in vs.values())
            for vs in bits.values()
        ):
            raise ValueError(f"Неполные попытки {row['case_id']}")
        cells = {
            k: {v: [{"correct": i} for i in vs[v]] for v in ("v1", "v2")} for k, vs in bits.items()
        }
        result = profile(cells, "correct")
        if result is None:
            raise ValueError(row["case_id"])
        vgrd = result["comparison"]["concordance"]
        rpd = compare_distances(*row["rpd"])["concordance"]
        original = result["coverage_at_2"]["originals"]
        values = {
            "vgrd": vgrd,
            "rpd": rpd,
            "vgrd_minus_rpd": vgrd - rpd,
            "ab": original["ab"],
            "best_repeat": max(original["aa"], original["bb"]),
            "split_gain": mean([split_gain(bits, "a", "b"), split_gain(bits, "ap", "bp")]),
            "steps1_minus_rpd": row["steps1"] - rpd,
            **{k: row[k] for k in ("text1", "text2", "steps1")},
        }
        if alt := row["alternative"]:
            for k in ("text1", "text2", "steps1"):
                values["matched_" + k] = row[k]
                values["other_" + k] = alt[k]
            values["matched_steps1_minus_text2"] = row["steps1"] - row["text2"]
            values["other_steps1_minus_text2"] = alt["steps1"] - alt["text2"]
            values["interaction"] = (
                values["matched_steps1_minus_text2"] - values["other_steps1_minus_text2"]
            )
        scores.append(values)
    summary = {}
    for key in sorted(set().union(*(s.keys() for s in scores))):
        x = np.array([s[key] for s in scores if key in s])
        idx = np.random.default_rng(0).integers(len(x), size=(10000, len(x)))
        summary[key] = {
            "tasks": len(x),
            "mean": float(x.mean()),
            "ci95": np.quantile(x[idx].mean(axis=1), [0.025, 0.975]).tolist(),
        }
    return summary


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/e1_audit")
def main(cfg: DictConfig) -> None:
    """Собрать компактные входы из архива или пересчитать опубликованный срез."""
    output = Path(HydraConfig.get().runtime.output_dir)
    if cfg.raw_dir in (None, "None"):
        data = json.loads(Path(cfg.scores).read_text(encoding="utf-8"))
    else:
        data = extract(Path(cfg.raw_dir))
        (output / "audit_inputs.json").write_text(
            "[\n" + ",\n".join(json.dumps(row, sort_keys=True) for row in data) + "\n]\n",
            encoding="utf-8",
        )
    summary = json.dumps(summarize(data), indent=2)
    (output / "audit_summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
