import pytest

from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.records import Completion, Problem, ProblemSamples


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        (r"... so the answer is $\boxed{204}$.", "204", True),
        (r"Thus $\boxed{\frac{1}{2}}$", "0.5", True),
        (r"We get \boxed{3}", "4", False),
        ("I don't know", "4", False),
    ],
)
def test_grade(response: str, gold: str, expected: bool) -> None:
    _, correct = MathVerifyGrader().grade(response, gold)
    assert correct is expected


def test_grade_all() -> None:
    record = ProblemSamples(
        Problem("p", "2+2?", "4"),
        [Completion(r"\boxed{4}", 3, None, "stop"), Completion(r"\boxed{5}", 3, None, "stop")],
    )
    MathVerifyGrader().grade_all([record])
    assert [c.correct for c in record.completions] == [True, False]
    assert record.completions[0].pred is not None
