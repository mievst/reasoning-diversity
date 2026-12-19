import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.e1_replay import load_completed, run_pair
from reasoning_diversity.cli.e1_report import paired_summary
from reasoning_diversity.grading import MathVerifyGrader
from reasoning_diversity.records import Completion
from reasoning_diversity.replay.controls import verify_control, verify_panel
from reasoning_diversity.replay.structured import PLAN_SCHEMA, READER_SCHEMA, score_answer
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine


def completion(text, finish_reason="stop"):
    return Completion(text=text, num_tokens=len(text), mean_nll=None, finish_reason=finish_reason)


def parsed(steps, answer, gold):
    sample = completion("scratch\n</think>\n" + json.dumps({"steps": steps, "answer": answer}))
    return score_answer(
        sample, SamplingConfig(enable_thinking=True), ["s1"], gold, MathVerifyGrader()
    )


def test_reader_keeps_thinking_outside_the_json_answer():
    grader = MathVerifyGrader()
    thinking = SamplingConfig(enable_thinking=True)
    aborted = completion(r"maybe \boxed{5}", "length")
    result = score_answer(aborted, thinking, ["s1"], "5", grader)
    assert result["json"] is None
    assert result["correct"] is False
    assert result["finish_reason"] == "length"

    result = parsed([{"id": "wrong", "status": "applied"}], "5", "5")
    assert result["correct"] is True
    assert result["structure_ok"] is False
    assert result["applied_and_correct"] is False


def test_control_disambiguates_substitution_at_the_same_correct_answer():
    swapped = parsed(
        [{"id": "s1", "status": "applied", "evidence": [["1", "2/3"]]}], "5/3", r"\frac53"
    )
    assert verify_control(swapped, "454", "common", 9) == "correct_without_verified_step"
    assert verify_control(swapped, "454", "branches", 9) == "verified_success"
    blocked = parsed(
        [{"id": "s1", "status": "blocked", "evidence": [["1", "2/3"]]}], None, r"\frac53"
    )
    assert verify_control(blocked, "454", "common", 9) == "verified_inapplicable"
    odd = parsed([{"id": "s1", "status": "blocked", "evidence": [["3", "1", "1"]]}], None, "5")
    assert verify_control(odd, "123", "parity", 9) == "verified_inapplicable"
    assert verify_control(odd, "123", "parity", 10) == "unverified"


def test_structured_pair_records_evidence_and_keeps_both_baselines():
    def generate(prompts, sampling, *, json_schema):
        if json_schema is PLAN_SCHEMA:
            plan = {"steps": [{"name": "solve", "operation": "solve", "condition": ""}]}
            return [[completion(json.dumps(plan))] for _ in prompts]
        assert json_schema is READER_SCHEMA
        answers = []
        for prompt in prompts:
            evidence = [["1", "1/3", "-4/3"]] if "substitution" in prompt else [["4", "-3"]]
            value = {
                "steps": [{"id": "s1", "status": "applied", "work": "", "evidence": evidence}],
                "answer": "-2",
            }
            answers.append([completion("thinking</think>" + json.dumps(value))] * sampling.n)
        return answers

    case = {
        "case_id": "q:414",
        "group": "414",
        "source_run": "q",
        "refs": [("414/1", 0), ("414/0", 0)],
        "question": "original",
        "texts": {p: p for p in ("a", "b", "ap", "bp")},
        "variants": {v: {"question": v, "answer": "-2"} for v in ("v1", "v2")},
    }
    result = run_pair(
        case,
        {"plan": "{solution}", "replay": "{problem} {evidence}"},
        generate,
        SamplingConfig(),
        SamplingConfig(n=2, enable_thinking=True),
        MathVerifyGrader(),
        {
            "plans": {
                "414/1": {"method": "substitution", "evidence": "substitution"},
                "414/0": {"method": "elimination", "evidence": "elimination"},
            },
            "parameters": {v: [3, 4, 1, 4, 3, 6] for v in ("v1", "v2")},
        },
    )
    for basis in ("answer_only", "reported_applied", "verified_steps"):
        assert result[basis]["comparison"]["concordance"] == 0.5
        assert result[basis]["signatures"]["a"] == [1, 1]
    assert not verify_panel(result["cells"]["a"]["v1"][0], "414", "elimination", [3, 4, 1, 4, 3, 6])


def test_paired_summary_groups_by_source_problem():
    first = {
        "group": "1",
        "answer_only": {"comparison": {"concordance": 1.0}},
        "rpd": {"concordance": 0.5},
    }
    duplicate = {**first, "answer_only": {"comparison": {"concordance": 0.0}}}
    other = {
        "group": "2",
        "answer_only": {"comparison": {"concordance": 1.0}},
        "rpd": {"concordance": 0.0},
    }
    result = paired_summary([first, duplicate, other], "answer_only", 1000, 0)
    assert result["tasks"] == 2
    assert result["pairs"] == 3
    assert result["higher_equal_lower"] == [1, 1, 0]
    assert result["vgrd_minus_rpd"]["mean"] == pytest.approx(0.5)


def test_resume_preserves_complete_records(tmp_path: Path):
    raw = tmp_path / "replay.jsonl"
    raw.write_bytes(b'{"case_id":"saved"}\n{"case_id":"incom')
    assert load_completed(raw) == {"saved": {"case_id": "saved"}}
    assert raw.read_bytes() == b'{"case_id":"saved"}\n'


def test_e1_hydra_engine_passes_native_dict_to_vllm(monkeypatch):
    fake_vllm = ModuleType("vllm")

    def llm(*, structured_outputs_config, **_kwargs):
        assert isinstance(structured_outputs_config, dict)
        assert structured_outputs_config == {
            "reasoning_parser": "qwen3",
            "enable_in_reasoning": False,
        }

    fake_vllm.LLM = llm  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(config_name="stage/e1_full")
    assert instantiate(cfg.engine).max_model_len == 32768


def test_chat_passes_structured_schema_and_thinking_to_vllm(monkeypatch):
    fake_vllm = ModuleType("vllm")
    fake_sampling = ModuleType("vllm.sampling_params")
    fake_vllm.SamplingParams = dict  # ty: ignore[unresolved-attribute]
    fake_sampling.StructuredOutputsParams = dict  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", fake_sampling)

    def chat(conversations, params, *, chat_template_kwargs):
        assert len(conversations) == 1
        assert params["structured_outputs"] == {"json": READER_SCHEMA}
        assert params["max_tokens"] is None
        assert chat_template_kwargs == {"enable_thinking": True}
        sample = SimpleNamespace(text="thinking</think>{}", token_ids=[1], finish_reason="stop")
        return [SimpleNamespace(outputs=[sample])]

    engine = VLLMEngine.__new__(VLLMEngine)
    engine.llm = SimpleNamespace(chat=chat)
    engine.seed = 0
    result = engine.chat_samples(
        ["prompt"],
        SamplingConfig(enable_thinking=True),
        full_context=True,
        json_schema=READER_SCHEMA,
    )
    assert result[0][0].text == "thinking</think>{}"
