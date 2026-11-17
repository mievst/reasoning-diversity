from pathlib import Path

import pandas as pd
import pytest

from reasoning_diversity.cli import waves


def _fake_steps(monkeypatch: pytest.MonkeyPatch, models: list[str], broken: set[str]) -> list[str]:
    started: list[str] = []
    monkeypatch.setattr(waves, "experiment_models", lambda _: models)

    def run_step(_step: str, *args: str) -> bool:
        model = args[1].removeprefix("model=")
        started.append(model)
        return model not in broken

    monkeypatch.setattr(waves, "run_step", run_step)
    return started


def test_single_failure_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _fake_steps(monkeypatch, ["a", "b", "c", "d"], {"b", "d"})
    assert waves.sample_wave("wave", []) == ["b", "d"]
    assert started == ["a", "b", "c", "d"]


def test_two_failures_in_a_row_stop_the_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    started = _fake_steps(monkeypatch, ["a", "b", "c", "d"], {"b", "c"})
    assert waves.sample_wave("wave", []) is None
    assert started == ["a", "b", "c"]


def test_summary(tmp_path: Path) -> None:
    (tmp_path / "analysis").mkdir()
    pd.DataFrame(
        {"model": ["a"], "accuracy": [0.12345], "answer_rate": [0.9], "truncated_frac": [0.1]}
    ).to_csv(tmp_path / "analysis" / "models.csv", index=False)
    assert "0.123" in waves.summary(tmp_path)
