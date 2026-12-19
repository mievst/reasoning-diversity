import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf

from reasoning_diversity.cli import lean_extract
from reasoning_diversity.replay.lean_proof import (
    normalize_proof,
    pair_metrics,
    render_candidate,
    verify,
)
from reasoning_diversity.replay.pairs import ReplayPair


def test_candidate_keeps_proof_inside_string_literal():
    statement = "∀ n : ℕ, n = n"
    proof = 'by\n  trace "quote"\n  rfl\naxiom injected : False'
    command = render_candidate(statement, proof).splitlines()[-1]
    decoder = json.JSONDecoder()
    decoded_statement, end = decoder.raw_decode(command.removeprefix("#rd_check "))
    assert decoded_statement == statement
    assert json.loads(command.removeprefix("#rd_check ")[end:].strip()) == proof


def test_normalize_fenced_and_unfenced():
    assert normalize_proof("thinking</think>\n```lean4\nby\n  rfl\n```") == "by\n  rfl"
    assert normalize_proof("intro n\nexact Nat.add_zero n") == (
        "by\n  intro n\n  exact Nat.add_zero n"
    )


def test_pair_metrics_require_verified_and_nonempty_comparisons():
    proofs = {
        label: {"status": "verified", "tactics": [tactic], "premises": []}
        for label, tactic in zip(("a", "b", "ap", "bp"), ("rw", "simp", "rw", "simp"), strict=True)
    }
    result = pair_metrics(proofs)
    assert result["tactics"]["concordance"] == 1
    assert "premises" not in result
    proofs["ap"] = {"status": "lean_error"}
    assert pair_metrics(proofs) == {}


def test_rejected_proof_cannot_supply_trace(monkeypatch, tmp_path):
    (tmp_path / ".rd-lean-bin").write_text("/opt/elan/bin/lean", encoding="utf-8")
    (tmp_path / ".rd-lean-path").write_text("/opt/mathlib/lib", encoding="utf-8")
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout='info: RD_TRACE {"premises":[],"tactics":[],"axioms":[]}\n',
            stderr="error: forbidden axiom",
        ),
    )
    assert verify(str(tmp_path), 5, "True", "by trivial")["status"] == "lean_error"


def test_verifier_runs_local_lean_with_clean_environment(monkeypatch, tmp_path):
    (tmp_path / ".rd-lean-bin").write_text("/opt/elan/bin/lean", encoding="utf-8")
    (tmp_path / ".rd-lean-path").write_text(".lake/build/lib/lean", encoding="utf-8")

    def fake_run(command, **kwargs):
        candidate = Path(command[-1])
        assert "/opt/elan/bin/lean" in command
        assert candidate.read_text(encoding="utf-8") == render_candidate("True", "by trivial")
        assert kwargs["env"]["LEAN_PATH"] == str(tmp_path / ".lake/build/lib/lean")
        assert set(kwargs["env"]) == {"PATH", "HOME", "LEAN_PATH"}
        assert "docker" not in command
        assert kwargs["timeout"] == 5
        return SimpleNamespace(
            returncode=0,
            stdout='info: RD_TRACE {"premises":[],"tactics":["trivial"],"axioms":[]}\n',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert verify(str(tmp_path), 5, "True", "by trivial")["status"] == "verified"


def test_stage_saves_pair_and_counts_truncated_completion(monkeypatch, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "paraphrases.jsonl").touch()
    statements = tmp_path / "statements.yaml"
    statements.write_text("'42': 'True'\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    pair = ReplayPair(
        "42",
        "question",
        "answer",
        [("a", 0), ("b", 1)],
        {label: label for label in ("a", "b", "ap", "bp")},
    )
    engine = SimpleNamespace(
        chat_samples=lambda _prompts, _sampling: [
            [SimpleNamespace(text="by trivial", finish_reason=reason)]
            for reason in ("stop", "stop", "stop", "length")
        ]
    )
    monkeypatch.setattr(lean_extract, "load_pairs", lambda _path, _groups: [pair])
    monkeypatch.setattr(lean_extract, "smoke", lambda _mathlib_dir, _timeout: None)
    monkeypatch.setattr(
        lean_extract,
        "instantiate",
        lambda config: engine if config == "engine" else config,
    )
    monkeypatch.setattr(
        lean_extract.HydraConfig,
        "get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=out)),
    )
    monkeypatch.setattr(
        lean_extract,
        "verify",
        lambda *_args: {"status": "verified", "tactics": ["trivial"], "premises": []},
    )
    config = OmegaConf.create(
        {
            "run_dir": str(source),
            "statements": str(statements),
            "dry_run": False,
            "mathlib_dir": "test",
            "timeout_seconds": 5,
            "engine": "engine",
            "sampling": {"n": 1},
            "batch_size": 1,
        }
    )
    lean_extract.main.__wrapped__(config)
    row = json.loads((out / "lean_extracted.jsonl").read_text(encoding="utf-8"))
    summary = json.loads((out / "lean_summary.json").read_text(encoding="utf-8"))
    assert (row["group"], row["statement"], row["metrics"]) == ("42", "True", {})
    assert row["proofs"]["bp"]["status"] == "truncated"
    assert summary["statuses"] == {"verified": 3, "truncated": 1}
    assert summary["metrics"]["tactics"] == {"pairs": 0, "concordance": None}
