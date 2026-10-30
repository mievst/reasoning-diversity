import pytest

from reasoning_diversity.grading import MathVerifyGrader, last_boxed
from reasoning_diversity.records import Completion, Problem, ProblemSamples


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        (r"... so the answer is $\boxed{204}$.", "204", True),
        (r"Thus $\boxed{\frac{1}{2}}$", "0.5", True),
        (r"We get \boxed{3}", "4", False),
        ("I don't know", "4", False),
        (r"First \boxed{3}, but actually \boxed{4}", "4", True),
    ],
)
def test_grade(response: str, gold: str, expected: bool) -> None:
    _, correct, _ = MathVerifyGrader().grade(response, gold)
    assert correct is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{1} then \boxed{\{2, 3\}}", r"\{2, 3\}"),
        (r"\fbox{7}", "7"),
        (r"\boxed {5}", "5"),
        (r"\boxed{\frac{1}{", None),  # обрезан
        ("no answer", None),
        (r"\boxed{1} and \boxed{2", "1"),  # последний не закрыт — берём предыдущий
    ],
)
def test_last_boxed(text: str, expected: str | None) -> None:
    assert last_boxed(text) == expected


def test_strict_ignores_unboxed_expressions() -> None:
    # Обрезанное рассуждение: нестрогий режим «находит» ответ в середине текста
    response = "Let x = 4. Then we need to compute 2x + 1 and"
    pred, correct, boxed = MathVerifyGrader().grade(response, "4")
    assert (pred, correct, boxed) == (None, False, False)
    pred, _, boxed = MathVerifyGrader(strict=False).grade(response, "4")
    assert pred is not None
    assert boxed is False


def test_grade_all() -> None:
    record = ProblemSamples(
        Problem("p", "2+2?", "4"),
        [Completion(r"\boxed{4}", 3, None, "stop"), Completion("4", 1, None, "stop")],
        greedy=Completion(r"\boxed{4}", 3, None, "stop"),
    )
    MathVerifyGrader().grade_all([record])
    assert [c.correct for c in record.completions] == [True, False]
    assert [c.boxed for c in record.completions] == [True, False]
    assert record.completions[0].pred is not None
    assert record.greedy is not None
    assert record.greedy.correct
