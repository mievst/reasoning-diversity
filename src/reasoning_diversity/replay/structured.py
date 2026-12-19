"""Структурированные планы и ответы E1."""

import json
from statistics import mean

from reasoning_diversity.grading import MathVerifyGrader, last_boxed
from reasoning_diversity.metrics.verifier_grounded import compare, coverage_at_2
from reasoning_diversity.records import Completion
from reasoning_diversity.replay.reader import final_text
from reasoning_diversity.sampling.engine import SamplingConfig

TEXT = {"type": "string"}


def object_schema(**properties: dict) -> dict:
    """Запретить пропуск или добавление полей."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


PLAN_SCHEMA = object_schema(
    steps={
        "type": "array",
        "maxItems": 5,
        "items": object_schema(name=TEXT, operation=TEXT, condition=TEXT),
    },
)
READER_SCHEMA = object_schema(
    steps={
        "type": "array",
        "maxItems": 5,
        "items": object_schema(
            id=TEXT,
            status={"type": "string", "enum": ["applied", "blocked", "unsure", "not_reached"]},
            work=TEXT,
            evidence={"type": "array", "items": {"type": "array", "items": TEXT}},
        ),
    },
    answer={"type": ["string", "null"]},
)


def payload(attempt: Completion, sampling: SamplingConfig) -> dict | None:
    """Прочитать JSON только из финальной части ответа."""
    try:
        value = json.loads(final_text(attempt.text, sampling))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def plan_steps(attempt: Completion, sampling: SamplingConfig) -> list[dict]:
    """Назначить шагам устойчивые идентификаторы внутри плана."""
    value = payload(attempt, sampling)
    steps = value.get("steps") if value is not None else None
    if not isinstance(steps, list) or not 1 <= len(steps) <= 5:
        return []
    keys = ("name", "operation", "condition")
    if any(
        not isinstance(step, dict)
        or any(not isinstance(step.get(key), str) for key in keys)
        or not step["operation"].strip()
        for step in steps
    ):
        return []
    return [
        {"id": f"s{index}", **{key: step[key] for key in keys}}
        for index, step in enumerate(steps, 1)
    ]


def score_answer(
    attempt: Completion,
    sampling: SamplingConfig,
    expected_steps: list[str],
    gold: str,
    grader: MathVerifyGrader,
) -> dict:
    """Отдельно сохранить структуру, самоотчёт и проверку ответа."""
    value = payload(attempt, sampling)
    steps = value.get("steps") if value is not None else None
    answer = value.get("answer") if value is not None else None
    structure_ok = (
        isinstance(steps, list)
        and all(
            isinstance(step, dict)
            and step.get("status") in ("applied", "blocked", "unsure", "not_reached")
            for step in steps
        )
        and [step.get("id") for step in steps] == expected_steps
    )
    status = "missing"
    if structure_ok:
        states = [step["status"] for step in steps]
        if all(state == "applied" for state in states):
            status = "applied"
        elif "blocked" in states:
            first = states.index("blocked")
            before = states[:first]
            after = states[first + 1 :]
            if all(item == "applied" for item in before) and all(
                item == "not_reached" for item in after
            ):
                status = "inapplicable"
            else:
                status = "unsure"
        else:
            status = "unsure"

    correct = False
    if isinstance(answer, str) and answer.strip():
        answer = answer.strip()
        for left, right in (("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if answer.startswith(left) and answer.endswith(right):
                answer = answer[len(left) : -len(right)].strip()
                break
        boxed = answer if last_boxed(answer) is not None else rf"\boxed{{{answer}}}"
        correct = grader.grade(boxed, gold)[1]
    return {
        "response": attempt.text,
        "num_tokens": attempt.num_tokens,
        "finish_reason": attempt.finish_reason,
        "json": value,
        "structure_ok": structure_ok,
        "reported_status": status,
        "correct": correct,
        "applied_and_correct": correct and status == "applied",
    }


def profile(cells: dict, basis: str) -> dict | None:
    """Сохранить обе оценки для тех же вариантов и попыток."""
    if set(cells) != {"a", "b", "ap", "bp"}:
        return None
    projected = {
        plan: {
            variant: {"correct": [attempt[basis] for attempt in attempts]}
            for variant, attempts in variants.items()
        }
        for plan, variants in cells.items()
    }
    signatures = {
        plan: [mean(variant["correct"]) for variant in variants.values()]
        for plan, variants in projected.items()
    }
    return {
        "signatures": signatures,
        "comparison": compare(signatures),
        "coverage_at_2": {
            "originals": coverage_at_2(projected, "a", "b"),
            "paraphrases": coverage_at_2(projected, "ap", "bp"),
        },
    }
