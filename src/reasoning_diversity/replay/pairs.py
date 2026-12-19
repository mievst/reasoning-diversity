"""Исходные решения и парафразы пилота E1."""

from dataclasses import dataclass
from pathlib import Path

from reasoning_diversity.records import (
    attach_steps,
    read_jsonl,
    read_paraphrase_pairs,
    resolve_paraphrase_pair,
)


@dataclass
class ReplayPair:
    """Два исходных решения и два парафраза одной задачи."""

    group: str
    question: str
    answer: str
    refs: list[tuple[str, int]]
    texts: dict[str, str]
    steps: dict[str, list[str] | None] | None = None


def load_pairs(run: Path, groups: set[str] | None, *, with_steps: bool = False) -> list[ReplayPair]:
    """Выбрать полные пары, сохраняя привязку к исходным сэмплам."""
    samples = read_jsonl(run / "samples.jsonl")
    if with_steps:
        attach_steps(run / "steps.jsonl", samples)
    records = {r.problem.id: r for r in samples}
    pairs = []
    for row in read_paraphrase_pairs(run / "paraphrases.jsonl"):
        if row.get("exclude"):
            continue
        refs = row["solutions"]
        a, b = refs
        left, right = records[a["problem_id"]], records[b["problem_id"]]
        problem = left.problem
        if problem.group is None or (groups is not None and problem.group not in groups):
            continue
        if (problem.group, problem.question, problem.answer) != (
            right.problem.group,
            right.problem.question,
            right.problem.answer,
        ):
            raise ValueError("В паре разные исходные задачи")
        originals, variants = resolve_paraphrase_pair(row, records)
        a, b = (record.completions[0] for record in originals)
        ap, bp = variants
        if not a.correct or not b.correct or ap is None or bp is None:
            continue
        completions = {"a": a, "b": b, "ap": ap.completions[0], "bp": bp.completions[0]}
        pairs.append(
            ReplayPair(
                problem.group,
                problem.question,
                problem.answer,
                [(ref["problem_id"], ref["index"]) for ref in refs],
                {key: completion.text for key, completion in completions.items()},
                {key: completion.steps for key, completion in completions.items()}
                if with_steps
                else None,
            )
        )
    return pairs
