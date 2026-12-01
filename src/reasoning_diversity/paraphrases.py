"""Парный тест устойчивости мер к переформулировке решения."""

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from reasoning_diversity.approaches import Concordance, _bootstrap_ci
from reasoning_diversity.engine import SamplingConfig, VLLMEngine
from reasoning_diversity.evaluation import encoder_of
from reasoning_diversity.grading import last_boxed
from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.embedding import release_models
from reasoning_diversity.records import Completion, Problem, ProblemSamples
from reasoning_diversity.steps import Annotator

PROMPT = """Rewrite the following math solution as a paraphrase. Change the wording and
presentation and, where safe, rename intermediate variables. Preserve the mathematical
method, all substantive steps, and the exact final boxed answer. Do not solve the problem
again or add an alternative method. Output only the rewritten solution, with the unchanged
boxed answer on its own final line. Then write <END_PARAPHRASE> on a separate line.

Problem:
{question}

Solution:
{solution}
"""
END = "<END_PARAPHRASE>"


@dataclass
class Source:
    """Решение из исходного прогона и его индекс в samples.jsonl."""

    problem: Problem
    index: int
    completion: Completion


def select_pairs(
    records: list[ProblemSamples], annotators: list[Annotator], limit: int, seed: int
) -> list[tuple[Source, Source]]:
    """До одной случайной пары из двух разных планов на задачу."""
    if limit < 1:
        raise ValueError("paraphrase.pairs должен быть положительным")
    fields = {annotator.field for annotator in annotators}
    groups: dict[str, list[list[Source]]] = defaultdict(list)
    for record in records:
        if record.problem.group is None:
            raise ValueError("для теста нужны сэмплы benchmark=approaches")
        eligible = [
            Source(record.problem, i, c)
            for i, c in enumerate(record.completions)
            if c.correct
            and c.finish_reason != "length"
            and last_boxed(c.text)
            and all(getattr(c, name) for name in fields)
            and ("code" not in fields or (c.code is not None and c.code["matches"]))
        ]
        if eligible:
            groups[record.problem.group].append(eligible)
    rng = random.Random(seed)
    candidates = [pools for pools in groups.values() if len(pools) >= 2]
    rng.shuffle(candidates)
    pairs = []
    for pools in candidates[:limit]:
        a, b = rng.sample(pools, 2)
        pairs.append((rng.choice(a), rng.choice(b)))
    return pairs


def generate(
    destination: Path,
    engine: VLLMEngine,
    sampling: SamplingConfig,
    annotators: list[Annotator],
    pairs: list[tuple[Source, Source]],
) -> None:
    """Переформулировать решения и заново извлечь шаги и код."""
    sources = [source for pair in pairs for source in pair]
    conversations, indices = [], []
    variants: list[ProblemSamples | None] = [None] * len(sources)
    for i, source in enumerate(sources):
        prompt = PROMPT.format(question=source.problem.question, solution=source.completion.text)
        messages = [{"role": "user", "content": prompt}]
        tokens = engine.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if len(tokens) + sampling.max_new_tokens <= engine.max_model_len:
            indices.append(i)
            conversations.append(messages)
    texts = engine.chat(conversations, sampling, {"enable_thinking": False}) if indices else []
    for i, raw in zip(indices, texts, strict=True):
        source = sources[i]
        text, marker, tail = raw.strip().rpartition(END)
        text = text.strip()
        if (
            marker
            and not tail.strip()
            and text != source.completion.text.strip()
            and last_boxed(text) == last_boxed(source.completion.text)
        ):
            variants[i] = ProblemSamples(
                source.problem, [Completion(text, 0, None, "stop", correct=True, boxed=True)]
            )
    records = [record for record in variants if record is not None]
    if records:
        for annotator in annotators:
            annotator.annotate(engine, records)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        for i in range(0, len(sources), 2):
            row = [
                {
                    "problem_id": source.problem.id,
                    "index": source.index,
                    "variant": asdict(record.completions[0]) if record else None,
                }
                for source, record in zip(sources[i : i + 2], variants[i : i + 2], strict=True)
            ]
            f.write(json.dumps({"solutions": row}, ensure_ascii=False) + "\n")
    temporary.replace(destination)


def evaluate(
    path: Path, records: list[ProblemSamples], metrics: list[ProblemMetric], protocol: Concordance
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сравнить расстояния внутри метода и между методами на тех же задачах."""
    lookup = {record.problem.id: record for record in records}
    rows = _read_pairs(path)
    included = []
    for row in rows:
        if row.get("exclude"):
            continue
        originals, variants = _resolve_pair(row, lookup)
        a, b = (record.completions[0] for record in originals)
        ap, bp = (record.completions[0] if record else None for record in variants)
        included.append((originals[0].problem, a, b, ap, bp))
    metrics = [m for m in metrics if not (m.requirements() & {"logprobs", "greedy"})]
    active = protocol.active_metrics(
        metrics, [*records, *(ProblemSamples(p, [a, b]) for p, a, b, _, _ in included)]
    )
    ordered = sorted(active, key=lambda m: (encoder_of(m) is not None, encoder_of(m) or ""))
    details, summary = [], []
    rng = np.random.default_rng(protocol.seed)
    for i, metric in enumerate(ordered):
        values = []
        for problem, a, b, ap, bp in included:
            distances = distance_checks(metric, problem, a, b, ap, bp)
            details.append({"metric": metric.name, "group": problem.group, **distances})
            if all(np.isfinite(v) for v in distances.values()):
                values.append(distances)
        valid = pd.DataFrame(values, columns=DISTANCE_COLUMNS)
        ranks = {}
        for between in ("between_originals", "between_paraphrases"):
            rank = pd.Series(0.0, index=valid.index)
            for within in ("within_a", "within_b"):
                rank += (valid[between] > valid[within]) + 0.5 * (valid[between] == valid[within])
            ranks[between] = rank / 2
        scores = (ranks["between_originals"] + ranks["between_paraphrases"]) / 2
        lo, hi = _bootstrap_ci(np.asarray(scores), protocol.bootstrap, rng)
        summary.append(
            {
                "metric": metric.name,
                "selected_pairs": len(rows),
                "included_pairs": len(included),
                "valid_pairs": len(valid),
                **valid.mean().to_dict(),
                "concordance_originals": ranks["between_originals"].mean(),
                "concordance_paraphrases": ranks["between_paraphrases"].mean(),
                "concordance": scores.mean(),
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
        following = encoder_of(ordered[i + 1]) if i + 1 < len(ordered) else None
        if encoder_of(metric) is not None and encoder_of(metric) != following:
            release_models()
    return pd.DataFrame(details), pd.DataFrame(summary)


def _read_pairs(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _resolve_pair(
    row: dict, lookup: dict[str, ProblemSamples]
) -> tuple[list[ProblemSamples], list[ProblemSamples | None]]:
    originals, variants = [], []
    for ref in row["solutions"]:
        record = lookup[ref["problem_id"]]
        completion = record.completions[ref["index"]]
        completion = replace(completion, code=ref.get("original_code", completion.code))
        originals.append(ProblemSamples(record.problem, [completion]))
        variant = ref["variant"]
        variants.append(
            ProblemSamples(record.problem, [Completion(**variant)]) if variant else None
        )
    return originals, variants


def reannotate_code(
    source: Path,
    destination: Path,
    records: list[ProblemSamples],
    engine: VLLMEngine,
    annotator: Annotator,
) -> None:
    """Перевести оригиналы и их готовые парафразы для точно тех же пар."""
    rows = _read_pairs(source)
    lookup = {record.problem.id: record for record in records}
    resolved = [_resolve_pair(row, lookup) for row in rows]
    pending = [record for pair in resolved for side in pair for record in side if record]
    if pending:
        annotator.annotate(engine, pending)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        for row, (originals, variants) in zip(rows, resolved, strict=True):
            for ref, original, variant in zip(row["solutions"], originals, variants, strict=True):
                ref["original_code"] = original.completions[0].code
                if variant is not None:
                    ref["variant"]["code"] = variant.completions[0].code
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(destination)


DISTANCE_COLUMNS = ("within_a", "within_b", "between_originals", "between_paraphrases")


def distance_checks(
    metric: ProblemMetric,
    problem: Problem,
    a: Completion,
    b: Completion,
    ap: Completion | None,
    bp: Completion | None,
) -> dict[str, float]:
    """Четыре расстояния. Симметризуем порядок пары для RPD с tie=first."""
    pairs = ((a, ap), (b, bp), (a, b), (ap, bp))
    return {
        name: float("nan")
        if x is None or y is None
        else (metric(ProblemSamples(problem, [x, y])) + metric(ProblemSamples(problem, [y, x]))) / 2
        for name, (x, y) in zip(DISTANCE_COLUMNS, pairs, strict=True)
    }
