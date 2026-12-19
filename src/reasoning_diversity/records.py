"""Формат сэмплов: одна строка samples.jsonl — одна задача со всеми её сэмплами.

Семплирование (GPU) и подсчёт метрик (CPU) связаны только через этот файл,
поэтому метрики можно пересчитывать на готовых сэмплах без повторной генерации.
"""

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

# Разметка сэмплов от rd-steps: поле Completion → файл рядом с samples.jsonl
ANNOTATIONS = {"steps": "steps.jsonl", "code": "code.jsonl"}


@dataclass
class Problem:
    """Задача бенчмарка."""

    id: str
    question: str
    answer: str
    # Указание, как решать (план подхода): идёт в промпт после условия, но не в question —
    # разметка (rd-steps) и метрики видят чистое условие
    hint: str | None = None
    # Исходная задача, если эта — её вариант (задача × подход в benchmarks.ApproachBenchmark)
    group: str | None = None

    @property
    def prompt_text(self) -> str:
        """Текст задачи для промпта: условие и, если есть, указание."""
        return self.question if self.hint is None else f"{self.question}\n\n{self.hint}"


@dataclass
class Completion:
    """Один сэмпл модели для задачи."""

    text: str
    num_tokens: int
    # Средний -log p сэмплированного токена — несмещённая оценка средней энтропии по шагам
    mean_nll: float | None
    finish_reason: str | None
    pred: str | None = None
    correct: bool = False
    # Есть ли в ответе закрытый \boxed{} (в строгом режиме грейдера без него ответа нет)
    boxed: bool = False
    # Ключевые шаги решения (rd-steps, для RPD); хранятся отдельно в steps.jsonl
    steps: list[str] | None = None
    # Перевод решения в Python (rd-steps): {"code", "output", "matches"}; в code.jsonl
    code: dict | None = None


@dataclass
class ProblemSamples:
    """Задача и все сгенерированные для неё сэмплы."""

    problem: Problem
    completions: list[Completion] = field(default_factory=list)
    # Жадный ответ (T = 0) для pass@1 в Potential@k; хранится отдельно в greedy.jsonl
    greedy: Completion | None = None

    @property
    def num_correct(self) -> int:
        """Число верных сэмплов."""
        return sum(c.correct for c in self.completions)


def write_jsonl(path: str | Path, records: Iterable[ProblemSamples], append: bool = False) -> None:
    """Записать сэмплы в jsonl (без шагов и жадного ответа — они в отдельных файлах)."""
    with Path(path).open("a" if append else "w", encoding="utf-8") as f:
        for record in records:
            raw = asdict(record)
            raw.pop("greedy")
            for completion in raw["completions"]:
                for name in ANNOTATIONS:
                    completion.pop(name)
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")


def complete_problem_ids(path: str | Path) -> list[str]:
    """Id задач, записанных в jsonl целиком; оборванный хвост (упали при записи) отрезается."""
    ids, size = [], 0
    with Path(path).open("rb") as f:
        for line in f:
            try:
                if not line.endswith(b"\n"):
                    break
                ids.append(json.loads(line)["problem"]["id"])
            except (ValueError, KeyError, TypeError):
                break
            size += len(line)
    os.truncate(path, size)
    return ids


def write_annotations(path: str | Path, records: Iterable[ProblemSamples], field: str) -> None:
    """Записать разметку сэмплов (``steps``, ``code``): строка на задачу, значение на сэмпл."""
    with Path(path).open("w", encoding="utf-8") as f:
        for record in records:
            values = [getattr(c, field) for c in record.completions]
            raw = {"problem_id": record.problem.id, field: values}
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")


def attach_annotations(path: str | Path, records: list[ProblemSamples], field: str) -> None:
    """Подгрузить разметку в сэмплы (порядок задач и сэмплов должен совпадать)."""
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    name = Path(path).name
    if len(rows) != len(records):
        raise ValueError(f"в {name} {len(rows)} задач, в samples.jsonl — {len(records)}")
    for record, row in zip(records, rows, strict=True):
        if row["problem_id"] != record.problem.id or len(row[field]) != len(record.completions):
            raise ValueError(f"{name} не соответствует сэмплам задачи {record.problem.id}")
        for completion, value in zip(record.completions, row[field], strict=True):
            setattr(completion, field, value)


def write_steps(path: str | Path, records: Iterable[ProblemSamples]) -> None:
    """Записать шаги решений в steps.jsonl."""
    write_annotations(path, records, "steps")


def attach_steps(path: str | Path, records: list[ProblemSamples]) -> None:
    """Подгрузить шаги из steps.jsonl."""
    attach_annotations(path, records, "steps")


def attach_greedy(path: str | Path, records: list[ProblemSamples]) -> None:
    """Подгрузить жадные ответы из greedy.jsonl (формат samples.jsonl, один сэмпл на задачу)."""
    greedy = read_jsonl(path)
    if [g.problem.id for g in greedy] != [r.problem.id for r in records]:
        raise ValueError("задачи в greedy.jsonl не совпадают с samples.jsonl")
    for record, g in zip(records, greedy, strict=True):
        record.greedy = g.completions[0]


def read_jsonl(path: str | Path) -> list[ProblemSamples]:
    """Прочитать сэмплы из jsonl."""
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            records.append(
                ProblemSamples(
                    problem=Problem(**raw["problem"]),
                    completions=[Completion(**c) for c in raw["completions"]],
                )
            )
    return records


def read_paraphrase_pairs(path: Path) -> list[dict]:
    """Прочитать пары из артефакта парафразов."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def resolve_paraphrase_pair(
    row: dict, lookup: dict[str, ProblemSamples]
) -> tuple[list[ProblemSamples], list[ProblemSamples | None]]:
    """Найти сохранённые ответы по problem_id и индексу."""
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
