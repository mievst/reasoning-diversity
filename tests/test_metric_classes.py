import numpy as np
import pytest

from reasoning_diversity.metrics.capability import AnswerRate, GainAtK, PassAtK, PotentialAtK
from reasoning_diversity.metrics.diversity import RPD, DivEqu, TokenEntropy
from reasoning_diversity.metrics.equations import div_equ, extract_equations
from reasoning_diversity.records import Completion, Problem, ProblemSamples


def _c(text: str = "", correct: bool = False, nll: float | None = 1.0) -> Completion:
    return Completion(text=text, num_tokens=5, mean_nll=nll, finish_reason="stop", correct=correct)


def _record(*completions: Completion, greedy: Completion | None = None) -> ProblemSamples:
    return ProblemSamples(Problem("p", "q", "a"), list(completions), greedy)


def test_names() -> None:
    assert PassAtK(16, num_samples=16).name == "pass@16_n16"
    assert PotentialAtK(16).name == "potential@16"
    assert PotentialAtK(16, pass1="sampled").name == "potential@16_sampled"
    assert TokenEntropy(subset="correct", num_samples=16).name == "entropy@16_correct"
    assert DivEqu(name="custom").name == "custom"
    assert PassAtK(16, offset=32, num_samples=32).name == "pass@16_n32:64"
    assert DivEqu(subset="complete", num_samples=32).name == "div_equ@32_complete"
    assert GainAtK(16).name == "gain@16"


def test_pass_at_k_needs_k_samples() -> None:
    record = _record(_c(correct=True), _c())
    assert PassAtK(1)(record) == pytest.approx(0.5)
    assert np.isnan(PassAtK(4)(record))


def test_potential_weight() -> None:
    record = _record(_c(correct=True), _c(), greedy=_c(correct=False))
    metric = PotentialAtK(2)
    assert metric(record) == pytest.approx(1.0)  # pass@2
    assert metric.weight(record) == 1.0  # жадный ответ неверный → задача в оценке
    record.greedy = _c(correct=True)
    assert metric.weight(record) == 0.0  # уже решается → не вкладывается
    assert PotentialAtK(2, pass1="sampled").weight(record) == pytest.approx(0.5)
    assert metric.requirements() == {"greedy"}
    assert PotentialAtK(2, pass1="sampled").requirements() == frozenset()


def test_entropy_subset_and_num_samples() -> None:
    record = _record(_c(correct=True, nll=0.2), _c(nll=1.0), _c(correct=True, nll=0.6))
    assert TokenEntropy()(record) == pytest.approx(0.6)
    assert TokenEntropy(subset="correct")(record) == pytest.approx(0.4)
    assert TokenEntropy(num_samples=2)(record) == pytest.approx(0.6)
    assert np.isnan(TokenEntropy()(_record(_c(nll=None))))


def test_div_equ() -> None:
    texts = [r"$x+1=2$ so $x=1$ \boxed{1}", r"$x + 1 = 2$ hence $x=1$", r"no math"]
    assert extract_equations(texts[0]) == ["x+1=2", "x=1"]
    assert div_equ(texts) == pytest.approx(2 / 4)
    assert np.isnan(div_equ(["no equations"]))
    # После \boxed{ уравнения не берутся
    assert extract_equations(r"\boxed{1} $y=2$") == []


class _OneHot:
    def __init__(self) -> None:
        self.vocab = {"a": 0, "b": 1, "c": 2}

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.eye(3)[[self.vocab[t] for t in texts]]


def test_rpd_uses_only_completions_with_steps() -> None:
    with_steps = [_c(), _c(), _c()]
    with_steps[0].steps, with_steps[1].steps = ["a"], ["b"]
    record = _record(*with_steps)
    assert RPD(_OneHot())(record) == pytest.approx(1.0)
    with_steps[1].steps = None
    assert np.isnan(RPD(_OneHot())(record))


def test_offset_and_complete_subset() -> None:
    first, second = _c(nll=0.1), _c(nll=0.9)
    second.finish_reason = "length"
    record = _record(first, second, _c(nll=0.5))
    assert TokenEntropy(offset=1)(record) == pytest.approx(0.7)
    assert TokenEntropy(offset=1, num_samples=1)(record) == pytest.approx(0.9)
    assert TokenEntropy(subset="complete")(record) == pytest.approx(0.3)


def test_gain_at_k() -> None:
    # 1 верный из 4: pass@2 = 0.5, pass@1 = 0.25 → gain = 0.25
    record = _record(_c(correct=True), _c(), _c(), _c())
    assert GainAtK(2)(record) == pytest.approx(0.25)
    # Решается всегда или никогда → прироста нет
    assert GainAtK(2)(_record(_c(correct=True), _c(correct=True))) == pytest.approx(0.0)
    assert GainAtK(2)(_record(_c(), _c())) == pytest.approx(0.0)
    assert GainAtK(2).weight(record) == 1.0


def test_answer_rate() -> None:
    answered = _c()
    answered.pred = "4"
    assert AnswerRate()(_record(answered, _c())) == pytest.approx(0.5)
