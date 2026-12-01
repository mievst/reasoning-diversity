"""Бенчмарки: с HF Hub и задачи с размеченными подходами (Lee et al., EMNLP 2026)."""

import json
import urllib.request
from pathlib import Path
from typing import Literal

from reasoning_diversity.records import Problem

CACHE_DIR = Path.home() / ".cache" / "reasoning_diversity"


class HFBenchmark:
    """Бенчмарк из датасета на HF Hub с настраиваемыми полями."""

    def __init__(
        self,
        name: str,
        path: str,
        split: str,
        question_field: str = "problem",
        answer_field: str = "answer",
        id_field: str = "id",
        limit: int | None = None,
    ) -> None:
        """Описать бенчмарк.

        Args:
            name: Короткое имя (для имён прогонов и таблиц).
            path: Датасет на HF Hub.
            split: Сплит.
            question_field: Поле с условием.
            answer_field: Поле с эталонным ответом.
            id_field: Поле с идентификатором задачи.
            limit: Взять только первые ``limit`` задач (для отладки).
        """
        self.name = name
        self.path = path
        self.split = split
        self.question_field = question_field
        self.answer_field = answer_field
        self.id_field = id_field
        self.limit = limit

    def load(self) -> list[Problem]:
        """Загрузить задачи."""
        from datasets import load_dataset

        ds = load_dataset(self.path, split=self.split)
        if self.limit is not None:
            ds = ds.select(range(min(self.limit, len(ds))))
        return [
            Problem(
                id=str(row[self.id_field]),
                question=str(row[self.question_field]),
                answer=str(row[self.answer_field]),
            )
            for row in ds
        ]


HintStyle = Literal["plan", "idea", "name"]

# По системному промпту решателя авторов (filtering/check_feasible_plans.py, MIT):
# решать строго по выбранному плану, не переключаясь на другой способ
_HINT_HEADER = (
    "Solve the problem using the following approach. "
    "Keep strictly to it; do not switch to a different method."
)


def format_hint(approach: dict, style: HintStyle) -> str:
    """Указание решать задачу заданным подходом.

    Args:
        approach: Подход из датасета: ``name``, ``core_idea``, ``plan`` (список шагов).
        style: ``plan`` — название, идея и шаги плана (как у авторов); ``idea`` — без шагов;
            ``name`` — только название. Чем короче, тем меньше решение повторяет формулировки
            плана, которые поверхностные меры отличили бы и без разных подходов.
    """
    lines = [_HINT_HEADER, f"Approach: {approach['name']}"]
    if style in ("plan", "idea"):
        lines.append(f"Core idea: {approach['core_idea']}")
    if style == "plan":
        lines.append("Plan:")
        lines += [f"{i}. {step}" for i, step in enumerate(approach["plan"], 1)]
    return "\n".join(lines)


def _fetch(path: str) -> Path:
    """Локальный путь к файлу; URL скачивается один раз в ``CACHE_DIR``."""
    if not path.startswith(("http://", "https://")):
        return Path(path)
    local = CACHE_DIR / path.split("://", 1)[1].replace("/", "_")
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        urllib.request.urlretrieve(path, tmp)
        tmp.replace(local)
    return local


class ApproachBenchmark:
    """Задачи с несколькими размеченными подходами (Lee et al., EMNLP 2026).

    Данные — ``data/eval.jsonl`` из https://github.com/helmsman12/LLM_reasoning_diversity
    (MIT): 467 задач из train-части MATH, у каждой 3–4 плана решения (``response.approaches``),
    проверенных на решаемость; ``num_unique_approaches`` — сколько из них судья GPT-5.2 счёл
    разными по существу.

    Args:
        name: Имя бенчмарка (для имён прогонов).
        path: URL или локальный путь к jsonl.
        mode: ``approach`` — по задаче на каждую пару (задача, подход): id ``<index>/<j>``,
            план — в ``hint``, исходная задача — в ``group``; так число подходов в наборе
            решений известно по построению. ``free`` — задачи как есть, без указаний.
        hint: Насколько подробно описывать подход (``format_hint``).
        all_unique: Брать только задачи, где все планы признаны разными: иначе у двух
            планов один подход и метки подходов неверны (так 197 задач из 467).
        limit: Только первые ``limit`` задач (до разворота по подходам).
    """

    def __init__(
        self,
        name: str,
        path: str,
        mode: Literal["approach", "free"] = "approach",
        hint: HintStyle = "plan",
        all_unique: bool = True,
        limit: int | None = None,
    ) -> None:
        """Описать бенчмарк."""
        self.name = name
        self.path = path
        self.mode = mode
        self.hint = hint
        self.all_unique = all_unique
        self.limit = limit

    def rows(self) -> list[dict]:
        """Задачи датасета после фильтра."""
        with _fetch(self.path).open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if self.all_unique:
            rows = [
                r
                for r in rows
                if r.get("num_unique_approaches") == len(r["response"]["approaches"])
            ]
        return rows[: self.limit]

    def load(self) -> list[Problem]:
        """Загрузить задачи (в режиме ``approach`` — пары задача × подход)."""
        problems = []
        for row in self.rows():
            pid = str(row["index"])
            if self.mode == "free":
                problems.append(Problem(pid, row["problem"], str(row["answer"])))
                continue
            for j, approach in enumerate(row["response"]["approaches"]):
                problems.append(
                    Problem(
                        id=f"{pid}/{j}",
                        question=row["problem"],
                        answer=str(row["answer"]),
                        hint=format_hint(approach, self.hint),
                        group=pid,
                    )
                )
        return problems
