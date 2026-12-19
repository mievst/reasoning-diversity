"""Пайплайн без GPU: конфиги собираются, артефакты читаются, метрики и анализ считаются."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from reasoning_diversity.analysis.correlations import CorrelationAnalysis, correlate
from reasoning_diversity.analysis.evaluation import Evaluator
from reasoning_diversity.annotation.steps import StepExtractor
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.evaluate import evaluate_run
from reasoning_diversity.grading import MathVerifyGrader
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
from reasoning_diversity.sampling.engine import SamplingConfig
from reasoning_diversity.sampling.prompts import PromptTemplate

MODELS = sorted(p.stem for p in (Path(CONFIG_DIR) / "model").glob("*.yaml"))
# Эксперименты DAPO: жадный проход и n >= 16 (approaches проверяется в test_approaches.py)
EXPERIMENTS = sorted(p.stem for p in (Path(CONFIG_DIR) / "experiment").glob("dapo_*.yaml"))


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
        return compose(f"stage/{name}", overrides=overrides)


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
    assert steps.annotators.steps.sampling.temperature == pytest.approx(0.1)
    assert set(steps.annotators) == {"steps", "code"}
    # Окно разметчика вмещает решение до 8K токенов, промпт и ответ
    assert steps.model.max_model_len - steps.annotators.code.sampling.max_new_tokens >= 10_000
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
    metrics = instantiate(
        _compose("evaluate", ["run_dir=/tmp/run", "metrics=dapo_lexical"]).metrics
    )
    names = {m.name for m in metrics.values()}
    correlate = _compose("correlate", ["root=/tmp/run"])
    assert set(correlate.analysis.x) | set(correlate.analysis.y) <= names
    # Анализ знает и текстовые меры (metrics=dapo_lexical); без них колонки просто пропускаются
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
    from reasoning_diversity.analysis.correlations import correlate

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

    saved = json.loads((tmp_path / "meta.json").read_text())
    for key in ("sampling", "greedy"):
        saved[key]["_target_"] = "reasoning_diversity.engine.SamplingConfig"
    (tmp_path / "meta.json").write_text(json.dumps(saved))
    assert is_done(tmp_path, meta, files)  # переезд класса не требует повторного семплирования

    other = run_meta(_compose("sample", ["greedy=enabled", "sampling.n=4"]), num_problems=5)
    assert not is_done(tmp_path, other, files)  # другие параметры — перезапуск


class _FakeEngine:
    """Вместо vLLM: отвечает верно и запоминает порции; может упасть на заданной порции."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.chunks: list[list[str]] = []
        self.fail_at = fail_at

    def generate(
        self,
        problems: list[Problem],
        prompts: list[str],  # noqa: ARG002
        sampling: SamplingConfig,  # noqa: ARG002
    ) -> list[ProblemSamples]:
        if self.fail_at == len(self.chunks):
            raise RuntimeError("упали посередине")
        self.chunks.append([p.id for p in problems])
        return [ProblemSamples(p, [Completion(r"\boxed{1}", 3, 0.5, "stop")]) for p in problems]


def _pass_args(num: int = 5) -> tuple[list[Problem], list[str], SamplingConfig]:
    problems = [Problem(str(i), "q", "1") for i in range(num)]
    return problems, ["prompt"] * num, SamplingConfig(n=1)


def test_run_pass_writes_chunks_and_renames(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import run_pass

    problems, prompts, sampling = _pass_args()
    path = tmp_path / "samples.jsonl"
    engine = _FakeEngine()
    run_pass(engine, MathVerifyGrader(), problems, prompts, sampling, path, chunk_size=2)

    assert engine.chunks == [["0", "1"], ["2", "3"], ["4"]]
    assert [r.problem.id for r in read_jsonl(path)] == ["0", "1", "2", "3", "4"]
    assert all(r.num_correct == 1 for r in read_jsonl(path))
    assert not (tmp_path / "samples.partial.jsonl").exists()


def test_run_pass_resumes_after_crash(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import run_pass

    problems, prompts, sampling = _pass_args()
    path = tmp_path / "samples.jsonl"
    grader = MathVerifyGrader()
    with pytest.raises(RuntimeError):
        run_pass(_FakeEngine(fail_at=1), grader, problems, prompts, sampling, path, chunk_size=2)
    assert not path.exists()

    # Оборванная запись последней строки не должна попасть в результат
    partial = tmp_path / "samples.partial.jsonl"
    with partial.open("a", encoding="utf-8") as f:
        f.write('{"problem": {"id": "2"')

    engine = _FakeEngine()
    run_pass(engine, grader, problems, prompts, sampling, path, chunk_size=2)
    assert engine.chunks == [["2", "3"], ["4"]]
    assert [r.problem.id for r in read_jsonl(path)] == ["0", "1", "2", "3", "4"]


def test_run_pass_restarts_on_foreign_partial(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import run_pass

    problems, prompts, sampling = _pass_args(2)
    path = tmp_path / "samples.jsonl"
    write_jsonl(tmp_path / "samples.partial.jsonl", [ProblemSamples(Problem("x", "q", "1"))])
    engine = _FakeEngine()
    run_pass(engine, MathVerifyGrader(), problems, prompts, sampling, path, chunk_size=2)
    assert engine.chunks == [["0", "1"]]


def test_prepare_run_keeps_only_same_params(tmp_path: Path) -> None:
    from reasoning_diversity.cli.sample import PARTIAL_META, prepare_run, run_meta

    files = ["samples.jsonl", "greedy.jsonl"]
    meta = run_meta(_compose("sample", ["greedy=enabled", "benchmark.limit=5"]), num_problems=5)
    prepare_run(tmp_path, meta, files, resume=True)
    assert (tmp_path / PARTIAL_META).exists()

    (tmp_path / "samples.jsonl").write_text("готовый проход\n", encoding="utf-8")
    (tmp_path / "greedy.partial.jsonl").write_text("порция\n", encoding="utf-8")
    prepare_run(tmp_path, meta, files, resume=True)  # те же параметры — всё на месте
    assert (tmp_path / "samples.jsonl").exists()
    assert (tmp_path / "greedy.partial.jsonl").exists()

    other = run_meta(_compose("sample", ["greedy=enabled", "sampling.n=4"]), num_problems=5)
    prepare_run(tmp_path, other, files, resume=True)  # другие — начинаем заново
    assert not (tmp_path / "samples.jsonl").exists()
    assert not (tmp_path / "greedy.partial.jsonl").exists()


@pytest.mark.parametrize(("annotate", "k"), [("lite", 8), ("full", 16)])
def test_llm_experiment_configs_match(annotate: str, k: int) -> None:
    steps = _compose("steps", ["run_dir=/tmp/run", f"annotate={annotate}"])
    assert {instantiate(a).num_samples for a in steps.annotators.values()} == {k}
    cfg = _compose(
        "evaluate", ["run_dir=/tmp/run", "out_dir=/tmp/out", "metrics=llm", f"annotate={annotate}"]
    )
    metrics = instantiate(cfg.metrics)
    names = {m.name for m in metrics.values()}
    # Каждая мера на эмбеддингах — двумя энкодерами
    gemma, qwen = metrics["rpd_score"].encoder, metrics["rpd_score_qwen"].encoder
    assert gemma.model_name != qwen.model_name
    assert f"rpd_score@{k}" in names
    correlate = _compose(
        "correlate", ["root=/tmp/run", "analysis=llm", "paired=llm", f"annotate={annotate}"]
    )
    assert set(correlate.analysis.x) | set(correlate.analysis.y) <= names
    assert set(correlate.analysis.per_problem_y) <= names
    assert set(correlate.paired.metrics) <= names | {"mean_num_tokens", "truncated_frac"}
    assert correlate.analysis.groups.strong.column == "greedy_accuracy"


def test_evaluate_run_writes_to_out_dir(tmp_path: Path, records: list[ProblemSamples]) -> None:
    run_dir, out_dir = tmp_path / "wave" / "model", tmp_path / "rpd" / "wave" / "model"
    run_dir.mkdir(parents=True)
    write_jsonl(run_dir / "samples.jsonl", records)
    (run_dir / "meta.json").write_text('{"model": "m"}', encoding="utf-8")

    cfg = _compose("evaluate", ["run_dir=/tmp/run", "~metrics.embedding", "~metrics.rpd"])
    evaluate_run(run_dir, Evaluator(list(instantiate(cfg.metrics).values())), out_dir=out_dir)

    assert (out_dir / "results.json").exists()
    assert (out_dir / "per_problem.parquet").exists()
    assert json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))["model"] == "m"
    assert not (run_dir / "results.json").exists()


def test_step_extractor_limits_samples(records: list[ProblemSamples]) -> None:
    class Engine:
        max_model_len = 100_000

        class tokenizer:  # noqa: N801
            encode = staticmethod(str.split)

        def chat(self, conversations: list, sampling: object, kwargs: object) -> list[str]:  # noqa: ARG002
            return ["" for _ in conversations]

    prompts_seen = []
    engine = Engine()
    original = engine.chat

    def chat(conversations: list, sampling: object, kwargs: object) -> list[str]:
        prompts_seen.extend(conversations)
        return original(conversations, sampling, kwargs)

    engine.chat = chat  # ty: ignore[invalid-assignment]
    sampling = SamplingConfig(max_new_tokens=10)
    StepExtractor(sampling, num_samples=1).annotate(engine, records)  # ty: ignore[invalid-argument-type]
    assert len(prompts_seen) == len(records)
    assert all(c.steps is None for r in records for c in r.completions)  # "" не разобрался


def test_correlation_with_empty_group_and_control() -> None:
    empty = np.array([], dtype=float)
    assert correlate(empty, empty, bootstrap=10, seed=0, controls=empty)["n"] == 0
