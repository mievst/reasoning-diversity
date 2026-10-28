from math import comb

import pytest

from reasoning_diversity.metrics import mean_pass_at_k, pass_at_k


def test_all_correct_and_all_wrong() -> None:
    assert pass_at_k(10, 10, 1) == 1.0
    assert pass_at_k(10, 0, 5) == 0.0


def test_k_equals_one_is_accuracy() -> None:
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)


@pytest.mark.parametrize(("n", "c", "k"), [(10, 3, 2), (16, 1, 8), (64, 5, 16), (100, 50, 10)])
def test_matches_combinatorial_formula(n: int, c: int, k: int) -> None:
    expected = 1 - comb(n - c, k) / comb(n, k)
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_monotonic_in_k() -> None:
    values = [pass_at_k(32, 2, k) for k in range(1, 33)]
    assert values == sorted(values)


def test_mean_over_problems() -> None:
    assert mean_pass_at_k([4, 4], [4, 0], 2) == pytest.approx(0.5)


@pytest.mark.parametrize(("n", "c", "k"), [(5, 6, 1), (5, 2, 0), (5, 2, 6)])
def test_invalid_args(n: int, c: int, k: int) -> None:
    with pytest.raises(ValueError, match="нужно"):
        pass_at_k(n, c, k)
