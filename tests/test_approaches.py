import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from reasoning_diversity.analysis.approaches import (
    ApproachPool,
    CachedEncoder,
    Concordance,
    balanced_counts,
    build_pools,
    draw_set,
)
from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.diversity import CodeAst, DivEqu, TokenEntropy
from reasoning_diversity.records import Completion, Problem, ProblemSamples, read_jsonl, write_jsonl
from reasoning_diversity.sampling.benchmarks import ApproachBenchmark, format_hint

APPROACH = {"name": "Vieta", "core_idea": "use Vieta", "plan": ["write sums", "solve"]}


def _row(index: int, approaches: int, unique: int | None) -> dict:
    row = {
        "index": index,
        "problem": f"problem {index}",
        "answer": 5,
        "response": {"approaches": [dict(APPROACH, name=f"A{j}") for j in range(approaches)]},
    }
    if unique is not None:
        row["num_unique_approaches"] = unique
    return row


def test_approach_benchmark(tmp_path: Path) -> None:
    path = tmp_path / "eval.jsonl"
    rows = [_row(0, 4, 4), _row(1, 4, 3), _row(2, 3, 3), _row(3, 4, None)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    problems = ApproachBenchmark("a", str(path)).load()
    assert [p.id for p in problems] == ["0/0", "0/1", "0/2", "0/3", "2/0", "2/1", "2/2"]
    assert {p.group for p in problems} == {"0", "2"}
    first = problems[0]
    assert first.question == "problem 0"
    assert first.answer == "5"
    assert first.hint is not None
    assert "Approach: A0" in first.hint
    assert first.prompt_text.startswith("problem 0\n\n")

    free = ApproachBenchmark("a", str(path), mode="free", all_unique=False).load()
    assert [p.id for p in free] == ["0", "1", "2", "3"]
    assert all(p.hint is None and p.prompt_text == p.question for p in free)
    assert len(ApproachBenchmark("a", str(path), limit=1).load()) == 4


def test_format_hint_styles() -> None:
    plan = format_hint(APPROACH, "plan")
    assert "Core idea: use Vieta" in plan
    assert "1. write sums\n2. solve" in plan
    idea = format_hint(APPROACH, "idea")
    assert "Core idea" in idea
    assert "Plan:" not in idea
    assert "Core idea" not in format_hint(APPROACH, "name")


def test_hint_and_group_roundtrip(tmp_path: Path) -> None:
    problem = Problem("0/1", "q", "a", hint="h", group="0")
    write_jsonl(tmp_path / "s.jsonl", [ProblemSamples(problem, [])])
    assert read_jsonl(tmp_path / "s.jsonl")[0].problem == problem


def test_balanced_counts() -> None:
    assert balanced_counts(4, 1) == [4]
    assert balanced_counts(4, 3) == [2, 1, 1]
    assert balanced_counts(4, 4) == [1, 1, 1, 1]


def _c(
    approach: int,
    i: int = 0,
    correct: bool = True,
    finish_reason: str = "stop",
    code: dict | None = None,
) -> Completion:
    return Completion(
        text=f"A{approach} #{i}",
        num_tokens=5,
        mean_nll=0.5,
        finish_reason=finish_reason,
        correct=correct,
        code=code,
    )


def _records(num_problems: int, approaches: int, per_approach: int) -> list[ProblemSamples]:
    return [
        ProblemSamples(
            Problem(f"{g}/{a}", "q", "1", hint="h", group=str(g)),
            [_c(a, i) for i in range(per_approach)],
        )
        for g in range(num_problems)
        for a in range(approaches)
    ]


def test_draw_set() -> None:
    pool = ApproachPool("0", Problem("0", "q", "1"), {"a": [_c(0, i) for i in range(4)]})
    pool.solutions["b"] = [_c(1)]
    rng = np.random.default_rng(0)
    one = draw_set(pool, 1, 4, rng)
    assert one is not None
    assert {c.text[:2] for c in one} == {"A0"}
    assert draw_set(pool, 2, 4, rng) is None  # у b одно решение, а нужно 2
    pool.solutions["b"].append(_c(1, 1))
    two = draw_set(pool, 2, 4, rng)
    assert two is not None
    assert sorted(c.text for c in two).count("A1 #0") <= 1
    assert {c.text[:2] for c in two} == {"A0", "A1"}


def test_build_pools_filters() -> None:
    record = ProblemSamples(
        Problem("0/0", "q", "1", group="0"),
        [
            _c(0, 0, code={"code": "x = 1", "output": "1", "matches": True}),
            _c(0, 1, correct=False, code={"code": "x = 1", "output": "1", "matches": True}),
            _c(0, 2, finish_reason="length", code={"code": "x", "output": "1", "matches": True}),
            _c(0, 3),  # без перевода — не годится для кодовой меры
        ],
    )
    pools = build_pools([record], [CodeAst()])
    assert [c.text for c in pools[0].solutions["0/0"]] == ["A0 #0"]
    assert len(build_pools([record], [TokenEntropy()])[0].solutions["0/0"]) == 2
    with pytest.raises(ValueError, match="group"):
        build_pools([ProblemSamples(Problem("p", "q", "1"), [])], [])


class ApproachCount(ProblemMetric):
    """Число разных подходов в наборе — идеальная мера."""

    def base_name(self) -> str:
        return "oracle"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        return float(len({c.text[:2] for c in completions}))


class Constant(ApproachCount):
    def base_name(self) -> str:
        return "constant"

    def compute(self, record: ProblemSamples, completions: list[Completion]) -> float:  # noqa: ARG002
        return 1.0


def test_concordance_oracle_and_constant() -> None:
    records = _records(num_problems=4, approaches=4, per_approach=4)
    concordance = Concordance(k=4, tiers=[1, 2, 3], repeats=10, bootstrap=200)
    table, summary, info = concordance.run([ApproachCount(), Constant(), DivEqu()], records)
    assert info["problems"] == 4
    assert info["problems_per_tier"] == {1: 4, 2: 4, 3: 4}
    by = summary.set_index(["metric", "tier"])
    for tier in (1, 2, 3):
        assert by.loc[("oracle", tier), "concordance"] == 1.0
        assert by.loc[("oracle", tier), "above_random"]
        assert by.loc[("constant", tier), "concordance"] == 0.0
        assert by.loc[("constant", tier), "concordance_ties"] == 0.5
        assert by.loc[("constant", tier), "tie_rate"] == 1.0
        assert by.loc[("div_equ", tier), "valid_rate"] == 0.0  # в текстах нет формул
    assert set(table["pairs"]) == {10}


def test_concordance_skips_tiers_without_solutions() -> None:
    records = _records(num_problems=2, approaches=3, per_approach=2)
    _, summary, info = Concordance(k=4, tiers=[1, 2, 3], repeats=5).run([ApproachCount()], records)
    # Один подход × 4 решения не набрать (их по 2), трёх подходов против четырёх — нет
    assert info["problems_per_tier"] == {1: 0, 2: 2, 3: 0}
    assert list(summary["tier"]) == [2]


def test_cached_encoder() -> None:
    class Encoder:
        model_name = "fake"
        calls: list[list[str]] = []  # noqa: RUF012

        def encode(self, texts: list[str]) -> np.ndarray:
            self.calls.append(texts)
            return np.array([[len(t), 1.0] for t in texts])

    encoder = Encoder()
    cached = CachedEncoder(encoder)
    assert cached.encode(["a", "bb", "a"]).shape == (3, 2)
    assert cached.encode(["bb", "ccc"])[1, 0] == 3
    assert encoder.calls == [["a", "bb"], ["ccc"]]


def test_approaches_configs_compose() -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose("stage/approaches", overrides=["run_dir=x"])
        names = [m.name for m in instantiate(cfg.metrics).values()]
        sample = compose("stage/sample", overrides=["experiment=approaches", "model=qwen3.5_4b"])
        reviewed = compose("stage/steps", overrides=["run_dir=x", "code_protocol=reviewed"])
    assert {"div_equ_tex", "entropy", "rpd_score", "code_ast"} <= set(names)
    assert sample.benchmark.mode == "approach"
    assert sample.name == "approaches_plan_qwen3.5_4b"
    extractor = instantiate(reviewed.annotators.code)
    assert extractor.filename == "code_reviewed.jsonl"
    assert extractor.review.max_repairs == 1
