import numpy as np
import pytest

from reasoning_diversity.metrics import (
    distinct_n,
    mean_nll,
    pairwise_cosine_diversity,
    pairwise_ngram_diversity,
    token_entropy,
)


def test_token_entropy_uniform_and_peaked() -> None:
    vocab = 8
    assert token_entropy(np.zeros((3, vocab))) == pytest.approx(np.log(vocab))
    peaked = np.full((2, vocab), -1e9)
    peaked[:, 0] = 0.0
    assert token_entropy(peaked) == pytest.approx(0.0, abs=1e-6)


def test_mean_nll_estimates_entropy() -> None:
    rng = np.random.default_rng(0)
    probs = np.array([0.5, 0.25, 0.125, 0.125])
    entropy = -(probs * np.log(probs)).sum()
    tokens = rng.choice(len(probs), size=50_000, p=probs)
    assert mean_nll(np.log(probs[tokens]).tolist()) == pytest.approx(entropy, rel=0.02)


def test_mean_nll_empty() -> None:
    with pytest.raises(ValueError, match="пустая"):
        mean_nll([])


def test_distinct_n() -> None:
    assert distinct_n(["a b c", "a b c"], 1) == pytest.approx(0.5)
    assert distinct_n(["a b", "c d"], 2) == pytest.approx(1.0)
    assert np.isnan(distinct_n(["a"], 2))


def test_pairwise_ngram_diversity() -> None:
    assert pairwise_ngram_diversity(["x + y = 2", "x + y = 2"], 2) == pytest.approx(0.0)
    assert pairwise_ngram_diversity(["a b", "c d"], 1) == pytest.approx(1.0)
    assert np.isnan(pairwise_ngram_diversity(["a b"], 1))


def test_pairwise_cosine_diversity() -> None:
    same = np.array([[1.0, 0.0], [2.0, 0.0]])
    orthogonal = np.array([[1.0, 0.0], [0.0, 3.0]])
    assert pairwise_cosine_diversity(same) == pytest.approx(0.0)
    assert pairwise_cosine_diversity(orthogonal) == pytest.approx(1.0)
    assert np.isnan(pairwise_cosine_diversity(np.ones((1, 4))))


def test_tfidf_and_jaccard_similarity() -> None:
    from reasoning_diversity.metrics.lexical import (
        jaccard_similarity,
        tfidf_cosine_diversity,
        tfidf_similarity,
    )

    same = ["a b c", "a b c"]
    assert tfidf_cosine_diversity(same) == pytest.approx(0.0)
    assert tfidf_cosine_diversity(["a b", "c d"]) == pytest.approx(1.0)
    assert np.isnan(tfidf_cosine_diversity(["a b"]))
    # Общее слово весит меньше редких: расстояние больше, чем по сырым счётчикам (0.5)
    assert tfidf_cosine_diversity(["the x", "the y"]) > 0.5
    # Пустой ответ ни на что не похож, но матрица остаётся с единицами на диагонали
    sim = tfidf_similarity(["a b", ""])
    assert sim.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    jac = jaccard_similarity(["a b c", "a b d", ""], 1)
    assert jac[0, 1] == pytest.approx(2 / 4)
    assert jac[0, 2] == 0.0
    assert jac[2, 2] == 1.0
    assert 1.0 - jac[0, 1] == pytest.approx(pairwise_ngram_diversity(["a b c", "a b d"], 1))


def test_vendi_score() -> None:
    from reasoning_diversity.metrics.lexical import vendi_score

    assert vendi_score(np.eye(4)) == pytest.approx(4.0)  # все разные
    assert vendi_score(np.ones((4, 4))) == pytest.approx(1.0)  # все одинаковые
    two_groups = np.kron(np.eye(2), np.ones((2, 2)))
    assert vendi_score(two_groups) == pytest.approx(2.0)


def test_compression_diversity() -> None:
    import random

    from reasoning_diversity.metrics.lexical import compression_diversity

    rng = random.Random(0)
    texts = [" ".join(str(rng.random()) for _ in range(300)) for _ in range(4)]
    assert compression_diversity(texts) > 0.9  # общего нет
    assert compression_diversity([texts[0]] * 4) < 0.35  # одинаковые: около 1/4
    assert np.isnan(compression_diversity([texts[0], ""]))


def test_answer_entropy() -> None:
    import math

    from reasoning_diversity.metrics.lexical import answer_counts, answer_entropy

    assert sorted(answer_counts(["1", "2", "1", None])) == [1, 2]
    assert answer_entropy(["1", "1", None]) == 0.0
    assert answer_entropy(["1", "2"]) == pytest.approx(math.log(2))
    assert np.isnan(answer_entropy([None]))
