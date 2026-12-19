"""Дописывание обрезанных ответов до большего лимита длины и промпт базы OLMo-3."""

import json
import sys
import types
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.records import Completion, Problem, ProblemSamples, read_jsonl, write_jsonl
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose("stage/sample", overrides=overrides)


def test_olmo3_base_prompt_matches_rl_zero() -> None:
    # Olmo-3-7B-RL-Zero-Math: tokenizer.apply_chat_template(boxed_chat("QQQ"),
    # add_generation_prompt=True), отрисовано transformers 2026-11-09
    expected = (
        "Solve the following math problem step by step. The last line of your response should"
        " be the answer to the problem in form Answer: $Answer (without quotes) where $Answer"
        " is the answer to the problem.\n\nQQQ\nPlease reason step by step, and put your final"
        " answer within \\boxed{}.\n\nRemember to put your answer on its own line after"
        ' "Answer:"'
    )
    cfg = _compose(["model=olmo3_7b_base"])
    assert instantiate(cfg.model.prompt).build("QQQ") == expected


def _meta(max_new_tokens: int, n: int = 64) -> dict:
    from reasoning_diversity.cli.sample import run_meta

    cfg = _compose(
        [
            "greedy=enabled",
            "benchmark.limit=5",
            f"model.max_new_tokens={max_new_tokens}",
            f"sampling.n={n}",
        ]
    )
    return run_meta(cfg, num_problems=5)


@pytest.mark.parametrize("name", ["meta.json", "partial.meta.json"])
def test_extendable_only_for_longer_limit(tmp_path: Path, name: str) -> None:
    from reasoning_diversity.cli.sample import extendable

    (tmp_path / name).write_text(json.dumps(_meta(4096)))
    assert extendable(tmp_path, _meta(8192)) == tmp_path / name
    assert extendable(tmp_path, _meta(4096)) is None  # те же параметры — не дописываем
    assert extendable(tmp_path, _meta(2048)) is None  # лимит меньше — пересэмплировать
    assert extendable(tmp_path, _meta(8192, n=32)) is None  # другое ещё что-то — заново
    assert extendable(tmp_path / "нет", _meta(8192)) is None
    saved = _meta(4096)
    for key in ("sampling", "greedy"):
        saved[key]["_target_"] = "reasoning_diversity.engine.SamplingConfig"
    (tmp_path / name).write_text(json.dumps(saved))
    assert extendable(tmp_path, _meta(8192)) == tmp_path / name


class _ExtendEngine:
    """Вместо vLLM: обрезанный ответ дописывает верным концом."""

    def __init__(self) -> None:
        self.calls = 0

    def extend(
        self,
        records: list[ProblemSamples],
        prompts: list[str],  # noqa: ARG002
        sampling: SamplingConfig,
    ) -> int:
        self.calls += 1
        num = 0
        for record in records:
            for c in record.completions:
                if c.finish_reason == "length" and c.num_tokens < sampling.max_new_tokens:
                    c.text += r" \boxed{1}"
                    c.num_tokens += 3
                    c.finish_reason = "stop"
                    num += 1
        return num


def test_extend_pass_appends_and_regrades(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import extend_pass

    problems = [Problem(str(i), "q", "1") for i in range(3)]
    records = [
        ProblemSamples(
            p,
            [
                Completion(r"\boxed{1}", 5, 0.5, "stop"),
                Completion("long reasoning", 4096, 0.5, "length"),
            ],
        )
        for p in problems
    ]
    path = tmp_path / "samples.jsonl"
    write_jsonl(path, records)

    engine = _ExtendEngine()
    sampling = SamplingConfig(max_new_tokens=8192)
    extend_pass(engine, MathVerifyGrader(), problems, ["p"] * 3, sampling, path, chunk_size=2)

    out = read_jsonl(path)
    assert engine.calls == 2
    assert [r.problem.id for r in out] == ["0", "1", "2"]
    assert all(c.finish_reason == "stop" and c.correct for r in out for c in r.completions)
    assert out[0].completions[1].num_tokens == 4099
    assert not (tmp_path / "samples.extending.jsonl").exists()

    # Повторно: обрезанных нет — порции идут, но ничего не меняется
    extend_pass(engine, MathVerifyGrader(), problems, ["p"] * 3, sampling, path, chunk_size=2)
    assert read_jsonl(path) == out


def test_engine_extend_combines_nll(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: kw  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    seen: dict = {}

    class _LLM:
        def generate(self, prompts: list[str], params: list[dict]) -> list:
            seen["prompts"], seen["params"] = prompts, params
            out = types.SimpleNamespace(
                text=" end", token_ids=[1, 2], cumulative_logprob=-2.0, finish_reason="stop"
            )
            return [types.SimpleNamespace(outputs=[out]) for _ in prompts]

    engine = object.__new__(VLLMEngine)
    engine.llm, engine.seed = _LLM(), 0
    done = Completion("ok", 3, 0.5, "stop")
    cut = Completion("cut", 2, 1.0, "length")
    cut2 = Completion("cut2", 2, 1.0, "length")
    records = [ProblemSamples(Problem("a", "q", "1"), [done, cut, cut2])]

    assert engine.extend(records, ["P:"], SamplingConfig(n=64, max_new_tokens=6)) == 2
    assert seen["prompts"] == ["P:cut", "P:cut2"]
    assert [p["max_tokens"] for p in seen["params"]] == [4, 4]
    assert all(p["n"] == 1 for p in seen["params"])
    assert seen["params"][0]["seed"] != seen["params"][1]["seed"]
    assert (cut.text, cut.num_tokens, cut.finish_reason) == ("cut end", 4, "stop")
    assert cut.mean_nll == pytest.approx((1.0 * 2 + 2.0) / 4)
    assert done.text == "ok"
