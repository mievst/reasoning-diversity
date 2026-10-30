"""Пайплайн без GPU: конфиги собираются, артефакты читаются, метрики и анализ считаются."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from reasoning_diversity.analysis import CorrelationAnalysis
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.evaluate import evaluate_run
from reasoning_diversity.evaluation import Evaluator
from reasoning_diversity.prompts import PromptTemplate
from reasoning_diversity.records import (
    Completion,
    Problem,
    ProblemSamples,
    attach_greedy,
    attach_steps,
    read_jsonl,
    write_jsonl,
    write_steps,
)

MODELS = sorted(p.stem for p in (Path(CONFIG_DIR) / "model").glob("*.yaml"))
EXPERIMENTS = sorted(p.stem for p in (Path(CONFIG_DIR) / "experiment").glob("*.yaml"))


def _completion(text: str, correct: bool, nll: float = 0.5) -> Completion:
    return Completion(text=text, num_tokens=10, mean_nll=nll, finish_reason="stop", correct=correct)


@pytest.fixture
def records() -> list[ProblemSamples]:
    return [
        ProblemSamples(
            Problem("p1", "1+1?", "2"),
            [_completion("one plus one: $1+1=2$", True), _completion("add: $x=2$", True)],
        ),
        ProblemSamples(
            Problem("p2", "2+2?", "4"),
            [_completion("it is $y=5$", False, 1.0), _completion("it is $y=5$", False, 1.0)],
        ),
    ]


def _compose(name: str, overrides: list[str]):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose(name, overrides=overrides)


def test_jsonl_roundtrip_with_steps_and_greedy(
    tmp_path: Path, records: list[ProblemSamples]
) -> None:
    records[0].completions[0].steps = ["add", "answer"]
    records[0].greedy = _completion("$1+1=2$", True)
    records[1].greedy = _completion("$y=5$", False)
    write_jsonl(tmp_path / "samples.jsonl", records)
    write_steps(tmp_path / "steps.jsonl", records)
    greedy = [ProblemSamples(r.problem, [r.greedy]) for r in records if r.greedy is not None]
    write_jsonl(tmp_path / "greedy.jsonl", greedy)

    loaded = read_jsonl(tmp_path / "samples.jsonl")
    assert all(r.greedy is None for r in loaded)
    attach_steps(tmp_path / "steps.jsonl", loaded)
    attach_greedy(tmp_path / "greedy.jsonl", loaded)
    assert loaded == records


def test_attach_steps_mismatch(tmp_path: Path, records: list[ProblemSamples]) -> None:
    write_steps(tmp_path / "steps.jsonl", records[:1])
    with pytest.raises(ValueError, match="задач"):
        attach_steps(tmp_path / "steps.jsonl", records)


@pytest.mark.parametrize("model", MODELS)
def test_every_model_config_composes(model: str) -> None:
    cfg = _compose("sample", [f"model={model}"])
    assert cfg.model.max_new_tokens < cfg.model.max_model_len
    if "prompt" in cfg.model:
        prompt = instantiate(cfg.model.prompt)
        assert isinstance(prompt, PromptTemplate)
        assert "What is 2+2?" in prompt.template.format(question="What is 2+2?")


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiments_compose(experiment: str) -> None:
    cfg = _compose("sample", [f"experiment={experiment}"])
    assert cfg.greedy.temperature == 0.0
    assert instantiate(cfg.sampling).n >= 16


def test_other_configs_compose() -> None:
    steps = _compose("steps", ["run_dir=/tmp/run"])
    assert steps.extractor.sampling.temperature == pytest.approx(0.1)
    correlate = _compose("correlate", ["root=/tmp/run"])
    assert "potential@16_n16" in correlate.analysis.y
    assert "div_equ@16" in correlate.paired.metrics


def test_prompt_override_without_chat_template() -> None:
    cfg = _compose("sample", ["model=qwen2.5_math_1.5b", "prompt@model.prompt=boxed_plain"])
    text = instantiate(cfg.model.prompt).build("What is 2+2?")
    assert text.startswith("Question: What is 2+2?")
    assert r"\boxed{}" in text


def test_qwen_math_prompt_fields() -> None:
    cfg = _compose("sample", ["model=qwen2.5_math_1.5b"])
    prompt = instantiate(cfg.model.prompt)
    assert prompt.template.format(question="Q") == "Q"
    assert prompt.system.endswith(r"within \boxed{}.")


def test_metric_names_match_analysis() -> None:
    metrics = instantiate(_compose("evaluate", ["run_dir=/tmp/run", "metrics=dapo"]).metrics)
    names = {m.name for m in metrics.values()}
    correlate = _compose("correlate", ["root=/tmp/run"])
    assert set(correlate.analysis.x) | set(correlate.analysis.y) <= names
    # Метрики парного разбора: из набора dapo + пер-задачные колонки Evaluator
    assert set(correlate.paired.metrics) <= names | {"mean_num_tokens", "truncated_frac"}


def test_evaluate_run(tmp_path: Path, records: list[ProblemSamples]) -> None:
    cfg = _compose("evaluate", ["run_dir=/tmp/run", "~metrics.embedding", "~metrics.rpd"])
    evaluator = Evaluator(list(instantiate(cfg.metrics).values()))
    write_jsonl(tmp_path / "samples.jsonl", records)

    summary = evaluate_run(tmp_path, evaluator)
    assert summary["metrics"]["pass@1"] == pytest.approx(0.5)
    assert summary["metrics"]["entropy"] == pytest.approx(0.75)
    assert summary["metrics"]["entropy_correct"] == pytest.approx(0.5)
    # p1: 2 разных уравнения из 2; p2: одно и то же дважды → 0.5
    assert summary["metrics"]["div_equ"] == pytest.approx(0.75)
    assert summary["artifacts"] == ["logprobs"]
    table = pd.read_parquet(tmp_path / "per_problem.parquet")
    assert list(table["problem_id"]) == ["p1", "p2"]


def test_missing_artifacts_skip_metric(records: list[ProblemSamples]) -> None:
    metrics = instantiate(_compose("evaluate", ["run_dir=/tmp/run", "metrics=dapo"]).metrics)
    _, summary = Evaluator(list(metrics.values())).evaluate(records)
    # Жадных ответов нет → Potential@k с pass@1 по жадному пропускается, по сэмплам — нет
    assert "potential@16_n16" in summary["skipped"]
    assert "potential@16_sampled" not in summary["skipped"]


def _fake_run(path: Path, model: str, metrics: dict, greedy_accuracy: float) -> None:
    path.mkdir(parents=True)
    summary = {"metrics": metrics, "greedy_accuracy": greedy_accuracy}
    (path / "results.json").write_text(json.dumps(summary), encoding="utf-8")
    (path / "meta.json").write_text(json.dumps({"model": model}), encoding="utf-8")
    pd.DataFrame({"div_equ": [0.1, 0.5, 0.9], "potential": [0.2, 0.4, 0.8]}).to_parquet(
        path / "per_problem.parquet"
    )


def test_correlation_analysis(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for i in range(8):
        x = i / 8
        y = x + rng.normal(0, 0.01)
        _fake_run(tmp_path / f"m{i}", f"m{i}", {"div_equ": x, "potential": y}, greedy_accuracy=x)
    # Метрика не определена у модели (null в results.json) — анализ и графики не падают
    _fake_run(tmp_path / "m_none", "m_none", {"div_equ": None, "potential": 0.5}, 0.9)

    analysis = CorrelationAnalysis(
        x=["div_equ"],
        y=["potential"],
        groups={"all": None, "strong": {"column": "greedy_accuracy", "min": 0.4}},
        bootstrap=200,
    )
    result = analysis.run(tmp_path, tmp_path / "analysis").set_index("group")
    assert result.loc["all", "n"] == 8
    assert result.loc["strong", "n"] == 4  # i/8 >= 0.4 → i = 4..7
    assert result.loc["all", "pearson"] > 0.95
    assert result.loc["all", "pearson_lo"] <= result.loc["all", "pearson"]
    assert (tmp_path / "analysis" / "div_equ__vs__potential.png").exists()
    per_problem = pd.read_csv(tmp_path / "analysis" / "per_problem_correlations.csv")
    assert np.allclose(per_problem["spearman"], 1.0)


def test_partial_correlation_removes_confounder() -> None:
    from reasoning_diversity.analysis import correlate

    rng = np.random.default_rng(0)
    z = rng.normal(size=200)  # смешивающий фактор (например, доля обрезанных ответов)
    x = z + rng.normal(scale=0.3, size=200)
    y = z + rng.normal(scale=0.3, size=200)
    plain = correlate(x, y, bootstrap=0)
    partial = correlate(x, y, bootstrap=0, controls=z)
    assert plain["pearson"] > 0.8
    assert abs(partial["pearson"]) < 0.2
    assert abs(partial["spearman"]) < 0.2


def test_sample_skips_finished_run(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import is_done, run_meta

    cfg = _compose("sample", ["greedy=enabled", "benchmark.limit=5"])
    meta = run_meta(cfg, num_problems=5)
    files = ["samples.jsonl", "greedy.jsonl"]
    assert not is_done(tmp_path, meta, files)  # пусто

    (tmp_path / "samples.jsonl").write_text("")
    (tmp_path / "meta.json").write_text(json.dumps({"git_commit": "abc", **meta}))
    assert not is_done(tmp_path, meta, files)  # нет greedy.jsonl — упал посередине

    (tmp_path / "greedy.jsonl").write_text("")
    assert is_done(tmp_path, meta, files)

    other = run_meta(_compose("sample", ["greedy=enabled", "sampling.n=4"]), num_problems=5)
    assert not is_done(tmp_path, other, files)  # другие параметры — перезапуск
