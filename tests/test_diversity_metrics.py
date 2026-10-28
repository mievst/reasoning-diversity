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
