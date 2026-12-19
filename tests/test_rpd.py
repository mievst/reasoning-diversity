import numpy as np
import pytest

from reasoning_diversity.annotation.rpd_prompt import RPD_SUMMARY_PROMPT
from reasoning_diversity.annotation.steps import extract_boxed_json, parse_steps
from reasoning_diversity.metrics.rpd import (
    rpd_distance,
    rpd_matrix,
    rpd_mean,
    rpd_score,
    select_diverse,
)

E = np.eye(4)  # четыре ортогональных «шага»


def test_identical_solutions_have_zero_distance() -> None:
    assert rpd_distance(E[:3], E[:3]) == pytest.approx(0.0)


def test_disjoint_solutions_have_unit_distance() -> None:
    assert rpd_distance(E[:2], E[2:]) == pytest.approx(1.0)


def test_shorter_solution_is_reference() -> None:
    # Все шаги короткого решения есть в длинном → 0, в какую сторону ни считай
    assert rpd_distance(E[:2], E[:4]) == pytest.approx(0.0)
    assert rpd_distance(E[:4], E[:2]) == pytest.approx(0.0)


def test_equal_length_tie() -> None:
    a = np.stack([E[0], E[0]])
    b = np.stack([E[0], E[1]])
    # Как у авторов: опорное — первое, поэтому D несимметрична
    assert rpd_distance(a, b) == pytest.approx(0.0)
    assert rpd_distance(b, a) == pytest.approx(0.5)
    assert rpd_distance(a, b, tie="mean") == pytest.approx(rpd_distance(b, a, tie="mean"))


def test_empty_steps() -> None:
    empty = np.zeros((0, 4))
    assert rpd_distance(empty, E[:2]) == 1.0
    assert rpd_distance(empty, empty) == 0.0


def test_problem_score_and_mean() -> None:
    # Два одинаковых решения и одно непохожее: score — по самому «необычному»
    dist = rpd_matrix([E[:2], E[:2], E[2:]])
    assert rpd_score(dist) == pytest.approx(1.0)
    assert rpd_mean(dist) == pytest.approx(2 / 3)
    assert np.isnan(rpd_score(rpd_matrix([E[:2]])))


def test_select_diverse_mean_vs_min() -> None:
    dist = np.array(
        [
            [0.0, 0.9, 0.5, 0.2],
            [0.9, 0.0, 0.5, 0.95],
            [0.5, 0.5, 0.0, 0.4],
            [0.2, 0.95, 0.4, 0.0],
        ]
    )
    # Первое — с макс. средним расстоянием (1); дальше среднее и минимум совпадают на шаге 2
    assert select_diverse(dist, 2) == [1, 3]
    # На третьем шаге: mean до {1, 3} — у 0: 0.55, у 2: 0.45; min — у 0: 0.2, у 2: 0.4
    assert select_diverse(dist, 3, criterion="mean") == [1, 3, 0]
    assert select_diverse(dist, 3, criterion="min") == [1, 3, 2]


def test_select_diverse_takes_all_when_few() -> None:
    assert select_diverse(np.zeros((2, 2)), 3) == [0, 1]
    with pytest.raises(ValueError, match="нужно"):
        select_diverse(np.zeros((2, 2)), 0)


def test_parse_steps_authors_format() -> None:
    text = (
        "### Analysis\nThe solution sets up and solves.\n\n"
        '//boxed{\n  "logical_steps": [\n'
        '    {"step_title": "Step 1: Setup", "step_description": "Define the unknowns."},\n'
        '    {"step_title": null, "step_description": "Solve the system."},\n'
        '    {"step_title": "Step 3", "step_description": "   "}\n'
        "  ]\n}"
    )
    # Шаг без описания отбрасывается, заголовок не подставляется
    assert parse_steps(text) == ["Define the unknowns.", "Solve the system."]


@pytest.mark.parametrize(
    "text",
    [
        '{"logical_steps": [{"step_description": "x"}]}',  # без //boxed — как у авторов, не берём
        "//boxed{ broken",
        '//boxed{"logical_steps": []}',
        '//boxed{"other": 1}',
    ],
)
def test_parse_steps_failures(text: str) -> None:
    assert parse_steps(text) is None


def test_extract_boxed_json_nested() -> None:
    assert extract_boxed_json('pre //boxed{"a": {"b": 1}} post }') == {"a": {"b": 1}}


def test_prompt_is_authors_template() -> None:
    filled = RPD_SUMMARY_PROMPT.format(question_text="Q?", answer_cot="A.")
    assert "**Math Problem**:\nQ?" in filled
    assert "**Chain-of-Thought Solution to Analyze**:\nA." in filled
    assert "//boxed{...}" in filled  # двойные скобки шаблона раскрылись
