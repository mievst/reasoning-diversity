"""Проверки парного replay без весов моделей."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.metrics.verifier_grounded import compare, coverage_at_2
from reasoning_diversity.records import Completion
from reasoning_diversity.replay.pairs import ReplayPair
from reasoning_diversity.replay.reader import replay_pair, replay_plans
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine


def completion(text, finish_reason="stop"):
    return Completion(text=text, num_tokens=1, mean_nll=None, finish_reason=finish_reason)


@pytest.mark.parametrize("audit", [False, True])
def test_replay_preserves_trials_and_separates_methods(audit):
    """Оригиналы и парафразы проходят одинаковые варианты, у метода B ломается один."""
    texts = {"a": "method A", "b": "method B", "ap": "paraphrase A", "bp": "paraphrase B"}
    pair = ReplayPair("123", "original", "10", [("123/0", 0), ("123/1", 4)], texts)
    prompts = {
        "plan": "extract {solution}",
        "control": "control {problem}",
        "replay": "follow {plan} on {problem}",
    }

    def generate(requests, sampling):
        outputs = []
        for prompt in requests:
            if prompt.startswith("extract"):
                outputs.append([completion(prompt[-1])])
            elif "B on hard" in prompt:
                answer = "\\boxed{5}\n### **STATUS: INAPPLICABLE**" if audit else "INAPPLICABLE"
                outputs.append([completion(answer)] * sampling.n)
            else:
                answer = "5" if prompt.endswith("hard") else "10"
                outputs.append(
                    [completion(rf"\boxed{{{answer}}}" + "\n**STATUS: APPLIED**")] * sampling.n
                )
        return outputs

    result = replay_pair(
        pair,
        {"hard": {"question": "hard", "answer": "5"}},
        prompts,
        generate,
        SamplingConfig(),
        SamplingConfig(n=4),
        MathVerifyGrader(),
        audit=audit,
    )
    assert result["signatures"]["control"] == [1, 1]
    assert result["signatures"]["bp"] == [1, 0]
    assert result["comparison"]["concordance"] == 1
    assert result["coverage_at_2"]["originals"]["gain_over_best"] == 0
    assert result["coverage_at_2"]["paraphrases"]["premium"] == 0.5
    assert result["cells"]["b"]["hard"]["correct"] == [audit] * 4
    if audit:
        assert result["cells"]["b"]["hard"]["applied_and_correct"] == [False] * 4
    assert result["plans"] == {"a": "A", "b": "B", "ap": "A", "bp": "B"}


def test_same_signatures_tie_and_mismatched_families_fail():
    """За ничью полбалла, сравнение на разных наборах вариантов недопустимо."""
    signatures = {key: [1.0] for key in ("a", "b", "ap", "bp")}
    assert compare(signatures)["concordance"] == 0.5
    with pytest.raises(ValueError, match="zip"):
        compare({**signatures, "a": [1.0, 0.0]})


def test_reader_audit_records_status_separately_from_mathematical_correctness():
    """Статус модели не подменяет проверку числа и читается только из последней строки."""
    cells = replay_plans(
        {"manual": "substitute y = 2k"},
        {"hard": {"question": "9-dollar note", "answer": "5"}},
        {"replay": "{plan} on {problem}"},
        lambda _requests, _sampling: [
            [
                completion("y can be odd.\n### **Status: INAPPLICABLE**"),
                completion("\\boxed{5}\n**STATUS: APPLIED**"),
                completion("STATUS: APPLIED\n\\boxed{5}"),
                completion("\\boxed{5}\n### STATUS: UNSURE"),
                completion("\\boxed{4}\nSTATUS: APPLIED"),
            ]
        ],
        SamplingConfig(n=5),
        MathVerifyGrader(),
        audit=True,
    )
    cell = cells["manual"]["hard"]
    assert cell["reported_status"] == ["inapplicable", "applied", "missing", "unsure", "applied"]
    assert cell["correct"] == [False, True, True, True, False]
    assert cell["applied_and_correct"] == [False, True, False, False, False]


def test_reader_grades_final_text_and_records_interrupted_thinking():
    raw_responses = [
        "<think>Maybe \\boxed{4}.</think>\n\\boxed{5}\nSTATUS: APPLIED",
        "<think>Maybe \\boxed{5}.\nSTATUS: APPLIED",
    ]
    cells = replay_plans(
        {"a": "a plan"},
        {"hard": {"question": "new problem", "answer": "5"}},
        {"replay": "{plan} on {problem}"},
        lambda _requests, _sampling: [
            [completion(raw_responses[0]), completion(raw_responses[1], "length")]
        ],
        SamplingConfig(n=2, enable_thinking=True),
        MathVerifyGrader(),
        audit=True,
    )
    cell = cells["a"]["hard"]
    assert cell["responses"] == raw_responses
    assert cell["finish_reason"] == ["stop", "length"]
    assert cell["correct"] == [True, False]
    assert cell["reported_status"] == ["applied", "missing"]


@pytest.mark.parametrize(("full_context", "expected_limit"), [(True, None), (False, 128)])
@pytest.mark.parametrize("thinking", [False, True])
def test_chat_samples_passes_context_mode_to_vllm(
    monkeypatch, full_context, expected_limit, thinking
):
    """При полном окне движок сам считает остаток после токенизации промпта."""
    fake_vllm = ModuleType("vllm")
    fake_vllm.SamplingParams = dict  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    def chat(conversations, params, *, chat_template_kwargs):
        assert len(conversations) == 1
        assert params["max_tokens"] == expected_limit
        assert chat_template_kwargs == {"enable_thinking": thinking}
        sample = SimpleNamespace(text="done", token_ids=[1], finish_reason="stop")
        return [SimpleNamespace(outputs=[sample] * params["n"])]

    engine = VLLMEngine.__new__(VLLMEngine)
    engine.llm = SimpleNamespace(chat=chat)
    engine.seed = 0
    result = engine.chat_samples(
        ["problem"],
        SamplingConfig(n=2, max_new_tokens=128, enable_thinking=thinking),
        full_context=full_context,
    )
    assert result == [[completion("done"), completion("done")]]


def test_coverage_uses_one_best_plan_for_whole_family():
    """Выбор лучшего плана после усреднения сохраняет выигрыш от дополнения."""
    hit = {"correct": [True, True]}
    miss = {"correct": [False, False]}
    cells = {"a": {"x": hit, "y": miss}, "b": {"x": miss, "y": hit}}
    result = coverage_at_2(cells, "a", "b")
    assert result is not None
    assert result["gain_over_best"] == 0.5
    same = {"x": {"correct": [True, False, False, False]}}
    result = coverage_at_2({"a": same, "b": same}, "a", "b")
    assert result is not None
    assert result["aa"] == result["ab"] == result["bb"] == 0.5
