"""Формат сэмплов: одна строка samples.jsonl — одна задача со всеми её сэмплами.

Семплирование (GPU) и подсчёт метрик (CPU) связаны только через этот файл,
поэтому метрики можно пересчитывать на готовых сэмплах без повторной генерации.
"""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Problem:
    """Задача бенчмарка."""

    id: str
    question: str
    answer: str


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


def write_jsonl(path: str | Path, records: Iterable[ProblemSamples]) -> None:
    """Записать сэмплы в jsonl (без шагов и жадного ответа — они в отдельных файлах)."""
    with Path(path).open("w", encoding="utf-8") as f:
        for record in records:
            raw = asdict(record)
            raw.pop("greedy")
            for completion in raw["completions"]:
                completion.pop("steps")
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")


def write_steps(path: str | Path, records: Iterable[ProblemSamples]) -> None:
    """Записать шаги решений: строка на задачу, список шагов (или null) на каждый сэмпл."""
    with Path(path).open("w", encoding="utf-8") as f:
        for record in records:
            raw = {"problem_id": record.problem.id, "steps": [c.steps for c in record.completions]}
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")


def attach_steps(path: str | Path, records: list[ProblemSamples]) -> None:
    """Подгрузить шаги из steps.jsonl в сэмплы (порядок задач и сэмплов должен совпадать)."""
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != len(records):
        raise ValueError(f"в steps.jsonl {len(rows)} задач, в samples.jsonl — {len(records)}")
    for record, row in zip(records, rows, strict=True):
        if row["problem_id"] != record.problem.id or len(row["steps"]) != len(record.completions):
            raise ValueError(f"steps.jsonl не соответствует сэмплам задачи {record.problem.id}")
        for completion, steps in zip(record.completions, row["steps"], strict=True):
            completion.steps = steps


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
