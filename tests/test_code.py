"""Перевод решений в код (H1): разбор, исполнение, сверка с ответом трассы и кодовые меры."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from reasoning_diversity.annotation.code_translation import (
    CODE_PROMPT,
    CodeExtractor,
    CodeReview,
    parse_code,
    run_python,
    same_answer,
)
from reasoning_diversity.metrics.diversity import (
    CodeAst,
    CodeMatchRate,
    CodeSignature,
    CodeVendi,
)
from reasoning_diversity.metrics.program import (
    ast_tree,
    signature,
    signature_diversity,
    structured_signature,
    tree_edit_diversity,
)
from reasoning_diversity.records import (
    Completion,
    Problem,
    ProblemSamples,
    attach_annotations,
    write_annotations,
    write_jsonl,
)
from reasoning_diversity.sampling.engine import SamplingConfig

LOOP = "total = 0\nfor i in range(1, 11):\n    total += i\nprint(total)\n"
FORMULA = "n = 10\nanswer = n * (n + 1) // 2\nprint(answer)\n"
SYMPY = "import sympy as sp\nx = sp.symbols('x')\nprint(sp.solve(x - 55, x)[0])\n"


def test_parse_code_takes_last_block_after_thinking() -> None:
    text = "<think>```python\nprint(1)\n```</think>Here:\n```python\nprint(2)\n```"
    assert parse_code(text) == "print(2)\n"
    assert parse_code("```\nprint(3)\n```") == "print(3)\n"
    assert parse_code("no code") is None
    assert parse_code("<think>```python\nprint(1)\n```</think>none") is None


def test_run_python() -> None:
    assert run_python(LOOP) == "55"
    assert run_python(SYMPY) == "55"
    assert run_python("raise ValueError") is None
    assert run_python("pass") is None
    assert run_python("while True: pass", timeout=1) is None


def test_same_answer() -> None:
    assert same_answer("55", "55")
    assert same_answer("0.5", r"\frac{1}{2}")
    assert same_answer("sqrt(2)/2", r"\frac{\sqrt{2}}{2}")
    assert not same_answer("54", "55")


def test_prompt_formats_braces() -> None:
    text = CODE_PROMPT.format(question="Find {x}", solution=r"so \boxed{55}")
    assert "Find {x}" in text
    assert text.endswith(r"so \boxed{55}")


def _completion(text: str = r"... \boxed{55}", code: dict | None = None) -> Completion:
    return Completion(text, 5, 0.5, "stop", code=code)


class _Engine:
    max_model_len = 100_000

    class tokenizer:  # noqa: N801
        encode = staticmethod(str.split)

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers

    def chat(self, conversations: list, sampling: object, kwargs: object) -> list[str]:  # noqa: ARG002
        assert len(conversations) == len(self.answers)
        return self.answers


def test_code_extractor_annotates(tmp_path: Path) -> None:
    record = ProblemSamples(
        Problem("p", "Sum 1..10", "55"),
        [
            _completion(),
            _completion(r"wrong \boxed{54}"),
            _completion(),
            Completion("cut", 5, 0.5, "length"),
        ],
    )
    answers = [f"```python\n{LOOP}```", f"```python\n{LOOP}```", "no code"]
    sampling = SamplingConfig(max_new_tokens=10)
    engine = _Engine(answers)
    CodeExtractor(sampling=sampling, workers=2).annotate(engine, [record])  # ty: ignore[invalid-argument-type]

    first, wrong, unparsed, cut = record.completions
    assert first.code == {"code": LOOP, "output": "55", "matches": True}
    assert wrong.code is not None
    assert not wrong.code["matches"]  # код не дошёл до ответа трассы
    assert unparsed.code is None
    assert cut.code is None  # обрезанные не размечаются

    write_jsonl(tmp_path / "samples.jsonl", [record])  # code в samples.jsonl не пишется
    raw = json.loads((tmp_path / "samples.jsonl").read_text(encoding="utf-8"))
    assert "code" not in raw["completions"][0]
    write_annotations(tmp_path / "code.jsonl", [record], "code")
    loaded = ProblemSamples(record.problem, [_completion() for _ in range(4)])
    attach_annotations(tmp_path / "code.jsonl", [loaded], "code")
    assert [c.code for c in loaded.completions] == [c.code for c in record.completions]


def test_ast_tree() -> None:
    tree = ast_tree("x = f(1)\n")
    assert tree is not None
    labels, children = tree
    # Module → Assign → (Name, Call → (Name, Constant)); Load/Store не считаются
    assert labels == ["Module", "Assign", "Name", "Call", "Name", "Constant"]
    assert children == [[1], [2, 3], [], [4, 5], [], []]
    assert ast_tree("def (") is None


def test_tree_edit_diversity() -> None:
    # Имена и числа не важны, структура — важна
    renamed = LOOP.replace("total", "s").replace("11", "21")
    assert tree_edit_diversity([LOOP, renamed]) == pytest.approx(0.0)
    # Одна правка (замена метки Call → Subscript) / размер большего дерева
    one, two = "x = f(1)\n", "x = g[1]\n"
    assert tree_edit_diversity([one, two]) == pytest.approx(1 / 6)
    assert tree_edit_diversity([LOOP, FORMULA]) > 0.3
    assert np.isnan(tree_edit_diversity([LOOP, "def ("]))


def test_signature() -> None:
    assert signature(LOOP) == {"for", "call:range"}
    assert signature(SYMPY) == {"call:symbols", "call:solve"}
    recursive = "def f(n):\n    return 1 if n == 0 else n * f(n - 1)\nprint(f(3))\n"
    assert signature(recursive) == {"def", "recursion", "call:f"}
    assert signature_diversity([LOOP, LOOP]) == pytest.approx(0.0)
    assert signature_diversity([LOOP, SYMPY]) == pytest.approx(1.0)


def test_structured_signature_distinguishes_operator_nesting() -> None:
    codes = ["print(a / (b + c))", "print(a / b + c)"]
    assert signature_diversity(codes) == pytest.approx(0.0)
    assert signature_diversity(codes, structured=True) > 0


def test_code_review_repairs_literal_and_keeps_audit_history() -> None:
    review = CodeReview(
        draft_prompt="{solution}",
        review_prompt="{solution}\n{code}",
        repair_prompt="{solution}\n{code}\n{issue}",
        review_sampling=SamplingConfig(max_new_tokens=64),
    )
    extractor = CodeExtractor(sampling=SamplingConfig(max_new_tokens=64), review=review)
    record = ProblemSamples(Problem("p", "question", "2"), [_completion(r"one plus one \boxed{2}")])
    engine = Mock(max_model_len=128)
    engine.tokenizer.apply_chat_template.return_value = [1]
    accepted = json.dumps(
        {"status": "complete", "transition": "add", "evidence": "1 + 1", "issue": ""}
    )
    engine.chat.side_effect = [
        ["```python\nanswer = 2\nprint(answer)\n```"],
        [accepted],
        ["```python\nanswer = 1 + 1\nprint(answer)\n```"],
        [accepted],
    ]
    extractor.annotate(engine, [record])
    result = record.completions[0].code
    assert result is not None
    assert result["matches"]
    assert result["review_status"] == "complete"
    assert [entry["status"] for entry in result["review_history"]] == ["partial", "complete"]
    assert engine.chat.call_count == 4
    assert CodeSignature().select(record) == record.completions
    result["review_status"] = "partial"
    assert CodeSignature().select(record) == []


def test_structured_signature_normalizes_calls_and_ignores_unreferenced_function() -> None:
    original = """\
from fractions import Fraction as ratio
def compute():
    return ratio(1, 4) + 1
print(compute())
"""
    rewritten = """\
import sympy as sp
def unused():
    return sum(i ** 2 for i in range(10))
def answer():
    return sp.Rational(1, 4) + 1
print(answer())
"""
    expected = {"def", "call:rational", "op:Add"}
    assert structured_signature(original) == expected
    assert structured_signature(rewritten) == expected
    assert structured_signature("def (") is None


def test_code_metric_classes() -> None:
    def code(text: str, matches: bool) -> dict:
        return {"code": text, "output": "55", "matches": matches}

    record = ProblemSamples(
        Problem("p", "q", "55"),
        [
            _completion(code=code(LOOP, True)),
            _completion(code=code(LOOP, True)),
            _completion(code=code(SYMPY, False)),
            _completion(code=None),
        ],
    )
    assert CodeAst()(record) == pytest.approx(0.0)  # не совпавший перевод не берётся
    assert CodeAst(matched_only=False)(record) > 0.0
    assert CodeAst(matched_only=False).name == "code_ast_any"
    assert CodeSignature(num_samples=1).name == "code_signature@1"
    assert CodeSignature(structured=True).name == "code_signature_structured"
    assert np.isnan(CodeSignature(num_samples=1)(record))
    assert CodeMatchRate(num_samples=16).name == "code_match@16"
    assert CodeMatchRate()(record) == pytest.approx(2 / 3)
    assert CodeAst(num_samples=10, subset="correct").name == "code_ast@10_correct"
    assert CodeAst().requirements() == {"code"}


def test_code_vendi() -> None:
    class Encoder:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.array([[1.0, 0.0] if "for" in t else [0.0, 2.0] for t in texts])

    def completion(text: str) -> Completion:
        return _completion(code={"code": text, "output": "55", "matches": True})

    same = ProblemSamples(Problem("p", "q", "55"), [completion(LOOP), completion(LOOP)])
    assert CodeVendi(Encoder())(same) == pytest.approx(1.0)
    different = ProblemSamples(Problem("p", "q", "55"), [completion(LOOP), completion(SYMPY)])
    assert CodeVendi(Encoder())(different) == pytest.approx(2.0)
