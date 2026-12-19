"""Пилот E1 на проверенных вариантах задач."""

from collections.abc import Callable
from statistics import mean

from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.metrics.verifier_grounded import (
    compare,
    coverage_at_2,
    successful_attempts,
)
from reasoning_diversity.records import Completion
from reasoning_diversity.replay.pairs import ReplayPair
from reasoning_diversity.sampling.engine import SamplingConfig


def final_text(text: str, sampling: SamplingConfig) -> str:
    """В thinking-режиме Qwen оцениваем только текст после закрытия блока."""
    if sampling.enable_thinking:
        return text.partition("</think>")[2].strip()
    return text


def audit_attempts(responses: list[str], correct: list[bool]) -> dict[str, list]:
    """Прочитать статус из последней строки и учесть его вместе с оценкой ответа."""
    reported = []
    for text in responses:
        last_line = text.strip().rsplit("\n", 1)[-1].lstrip().lstrip("#")
        key, _, value = last_line.partition(":")
        status = value.strip(" *_`\t").lower()
        if key.strip(" *_`\t").lower() != "status" or status not in {
            "applied",
            "inapplicable",
            "unsure",
        }:
            status = "missing"
        reported.append(status)
    return {
        "reported_status": reported,
        "applied_and_correct": [
            ok and status == "applied" for ok, status in zip(correct, reported, strict=True)
        ],
    }


def replay_plans(
    plans: dict[str, str],
    variants: dict[str, dict[str, str]],
    prompts: dict[str, str],
    generate: Callable[[list[str], SamplingConfig], list[list[Completion]]],
    sampling: SamplingConfig,
    grader: MathVerifyGrader,
    *,
    audit: bool = False,
) -> dict:
    """Исполнить готовые планы и сохранить ответы и оценки для каждой ячейки."""
    cells = {}
    for label, plan in plans.items():
        if label != "control" and (not plan or plan == "NO_COHERENT_PLAN"):
            continue
        template = prompts["control" if label == "control" else "replay"]
        requests = [template.format(plan=plan, problem=v["question"]) for v in variants.values()]
        cells[label] = {}
        for (name, variant), attempts in zip(
            variants.items(), generate(requests, sampling), strict=True
        ):
            if len(attempts) != sampling.n:
                raise ValueError("Неполная группа ответов reader")
            responses = [attempt.text for attempt in attempts]
            finals = [final_text(text, sampling) for text in responses]
            correct = [grader.grade(text, variant["answer"])[1] for text in finals]
            cell = {
                "responses": responses,
                "correct": correct,
                "finish_reason": [attempt.finish_reason for attempt in attempts],
            }
            if audit and label != "control":
                cell.update(audit_attempts(finals, correct))
            cells[label][name] = cell
    return cells


def replay_pair(
    pair: ReplayPair,
    family: dict[str, dict[str, str]],
    prompts: dict[str, str],
    generate: Callable[[list[str], SamplingConfig], list[list[Completion]]],
    plan_sampling: SamplingConfig,
    replay_sampling: SamplingConfig,
    grader: MathVerifyGrader,
    *,
    audit: bool = False,
    include_original: bool = True,
    include_control: bool = True,
) -> dict:
    """Сохранить планы, ответы reader, бинарные оценки и сигнатуры для аудита."""
    variants = (
        {"original": {"question": pair.question, "answer": pair.answer}, **family}
        if include_original
        else family
    )
    requests = [
        prompts["plan"].format(problem=pair.question, solution=text) for text in pair.texts.values()
    ]
    plans = {}
    plan_finish_reason = {}
    for label, attempts in zip(pair.texts, generate(requests, plan_sampling), strict=True):
        (plan,) = attempts
        plans[label] = final_text(plan.text, plan_sampling).strip()
        plan_finish_reason[label] = plan.finish_reason
    reader_plans = {"control": "", **plans} if include_control else plans
    cells = replay_plans(
        reader_plans, variants, prompts, generate, replay_sampling, grader, audit=audit
    )
    signatures = {
        label: [mean(successful_attempts(cell)) for cell in by_variant.values()]
        for label, by_variant in cells.items()
    }
    return {
        "group": pair.group,
        "refs": pair.refs,
        "variants": variants,
        "plans": plans,
        "plan_finish_reason": plan_finish_reason,
        "cells": cells,
        "signatures": signatures,
        "coverage_at_2": {
            "originals": coverage_at_2(cells, "a", "b"),
            "paraphrases": coverage_at_2(cells, "ap", "bp"),
        },
        "comparison": compare(signatures) if pair.texts.keys() <= signatures.keys() else None,
    }
