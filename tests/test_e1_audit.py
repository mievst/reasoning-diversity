"""Проверки повторного анализа E1."""

import json
from pathlib import Path

import pytest

from reasoning_diversity.cli.e1_audit import split_gain, summarize

DATA = Path(__file__).resolve().parents[1] / "experiments/e1_full_run"


def test_release_matches_gpu_report():
    rows = json.loads((DATA / "audit_inputs.json").read_text(encoding="utf-8"))
    report = json.loads((DATA / "e1_summary.json").read_text(encoding="utf-8"))
    saved = report["by_basis"]["answer_only"]
    scores = summarize(rows)
    for key in ("vgrd", "rpd", "vgrd_minus_rpd"):
        assert scores[key]["tasks"] == saved["tasks"]
        assert scores[key]["mean"] == pytest.approx(saved[key]["mean"])
        assert scores[key]["ci95"] == pytest.approx(saved[key]["ci95"])
    with pytest.raises(ValueError, match="одна строка"):
        summarize(rows + rows[:1])


def test_split_gain_uses_held_out_trials_and_averages_ties():
    a = [1, 1, 0, 0]
    b = [0, 0, 1, 1]
    bits = {k: {"v1": v, "v2": v} for k, v in (("a", a), ("b", b))}
    # В двух разбиениях выбранный повтор проваливается, смесь всегда верна.
    # В остальных четырёх оба повтора верны, смесь верна в одном из двух порядков.
    assert split_gain(bits, "a", "b") == 0
    bits["a"]["v1"] = [1] * 4
    bits["a"]["v2"] = [0] * 4
    bits["b"]["v1"] = [0] * 4
    bits["b"]["v2"] = [1] * 4
    assert split_gain(bits, "a", "b") == 0.5
    bits["b"] = bits["a"]
    assert split_gain(bits, "a", "b") == 0
