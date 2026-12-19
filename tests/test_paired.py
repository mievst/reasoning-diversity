import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reasoning_diversity.analysis.correlations import PairedComparison, collect_runs, find_runs


def _run(root: Path, model: str, family: str, stage: str, problems: dict) -> Path:
    path = root / model
    path.mkdir(parents=True)
    (path / "meta.json").write_text(
        json.dumps({"model": model, "family": family, "stage": stage}), encoding="utf-8"
    )
    (path / "results.json").write_text(json.dumps({"metrics": {}}), encoding="utf-8")
    pd.DataFrame(problems).to_parquet(path / "per_problem.parquet")
    return path


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    ids = [f"p{i}" for i in range(50)]
    rng = np.random.default_rng(0)
    div = rng.uniform(0.6, 0.9, 50)
    _run(tmp_path, "base", "fam", "base", {"problem_id": ids, "div": div})
    # После RL разнообразие ниже на 0.2 на каждой задаче
    _run(tmp_path, "rl", "fam", "rl", {"problem_id": ids, "div": div - 0.2})
    _run(tmp_path, "sft", "fam", "sft", {"problem_id": ids, "div": div})
    # Другая семья без базы — пар нет (опора не найдена)
    _run(tmp_path, "lonely", "other", "rl", {"problem_id": ids, "div": div})
    return tmp_path


def test_auto_pairs_by_family_and_stage(runs: Path) -> None:
    table = collect_runs(find_runs(runs))
    pairs = PairedComparison(metrics=["div"]).find_pairs(table)
    assert sorted((a["model"], b["model"]) for a, b in pairs) == [("base", "rl"), ("base", "sft")]


def test_explicit_pairs(runs: Path) -> None:
    table = collect_runs(find_runs(runs))
    pairs = PairedComparison(metrics=["div"], pairs=[["sft", "rl"]]).find_pairs(table)
    assert [(a["model"], b["model"]) for a, b in pairs] == [("sft", "rl")]


def test_delta_and_interval(runs: Path, tmp_path: Path) -> None:
    result = PairedComparison(metrics=["div"], bootstrap=300).run(runs, tmp_path / "out")
    row = result.set_index("after").loc["rl"]
    assert row["delta"] == pytest.approx(-0.2)
    assert row["delta_lo"] == pytest.approx(-0.2)  # разница одинакова на всех задачах
    assert row["n_problems"] == 50
    assert result.set_index("after").loc["sft", "delta"] == pytest.approx(0.0)
    assert (tmp_path / "out" / "paired.csv").exists()
    assert (tmp_path / "out" / "paired__div.png").exists()


def test_weighted_metric_uses_weights(tmp_path: Path) -> None:
    ids = ["a", "b"]
    # Potential-подобная метрика: задача b у базы с весом 0 (решается с первой попытки)
    _run(
        tmp_path, "base", "f", "base", {"problem_id": ids, "pot": [0.2, 1.0], "pot__weight": [1, 0]}
    )
    _run(tmp_path, "rl", "f", "rl", {"problem_id": ids, "pot": [0.6, 0.8], "pot__weight": [1, 1]})
    result = PairedComparison(metrics=["pot"], bootstrap=0, plots=False).run(tmp_path, tmp_path)
    row = result.iloc[0]
    assert row["before_value"] == pytest.approx(0.2)
    assert row["after_value"] == pytest.approx(0.7)
