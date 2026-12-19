"""Lean verification and distance metrics for four worked solutions."""

import json
import os
import re
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

_LABELS = ("a", "b", "ap", "bp")
DEFAULT_MATHLIB_DIR = "/opt/mathlib"
_DISTANCES = (("a", "ap"), ("b", "bp"), ("a", "b"), ("ap", "bp"))
_TACTIC_WRAPPERS = {
    "by",
    "null",
    "Lean.Parser.Term.byTactic",
    "Lean.Parser.Tactic.tacticSeq",
    "Lean.Parser.Tactic.tacticSeq1Indented",
    "Lean.Parser.Tactic.tacticSeqBracketed",
}


def render_candidate(statement: str, proof: str) -> str:
    """Send the proposition and the proof as separate Lean string literals."""
    # Lean and JSON share these basic escapes. Keep Unicode in its literal form.
    for value in (statement, proof):
        if any(ord(char) < 32 and char not in "\n\r\t" for char in value):
            raise ValueError("Unsupported control character")
    statement, proof = (json.dumps(s, ensure_ascii=False) for s in (statement, proof))
    return (
        "import RDCheck\n"
        "set_option Elab.async false\n"
        "set_option autoImplicit false\n"
        "set_option maxRecDepth 4096\n"
        "set_option warningAsError true\n"
        f"#rd_check {statement} {proof}\n"
    )


def verify(mathlib_dir: str, timeout: int, statement: str, proof: str) -> dict:
    """Compile one candidate with the installed Lean checker."""
    try:
        source = render_candidate(statement, proof)
    except ValueError as exc:
        return {"status": "format_error", "diagnostics": str(exc)}
    try:
        root = Path(mathlib_dir).resolve()
        lean_bin = (root / ".rd-lean-bin").read_text(encoding="utf-8").strip()
        entries = (root / ".rd-lean-path").read_text(encoding="utf-8").strip()
        # Lake reports package directories relative to its project root.
        lean_path = os.pathsep.join(
            path if os.path.isabs(path) else str(root / path)
            for path in entries.split(os.pathsep)
            if path
        )
    except OSError as exc:
        raise RuntimeError("Install the Lean checker with bash lean/install.sh") from exc

    with TemporaryDirectory(prefix="rd-lean-") as directory:
        candidate = Path(directory) / "Candidate.lean"
        candidate.write_text(source, encoding="utf-8")
        command = [lean_bin, "-DmaxHeartbeats=500000", str(candidate)]
        if os.name == "posix" and os.geteuid() == 0:
            # The research container runs as root. Give Lean read access to the input only.
            Path(directory).chmod(0o755)
            candidate.chmod(0o644)
            command = [
                "setpriv",
                "--reuid=65534",
                "--regid=65534",
                "--clear-groups",
                "--no-new-privs",
                *command,
            ]
        try:
            proc = subprocess.run(
                command,
                cwd=directory,
                env={"PATH": "/usr/bin:/bin", "HOME": directory, "LEAN_PATH": lean_path},
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout"}
        except OSError as exc:
            raise RuntimeError("Failed to launch Lean; run bash lean/install.sh") from exc
    output = proc.stdout + proc.stderr
    if proc.returncode in {125, 126, 127}:
        raise RuntimeError(f"Lean verifier failed to start: {output}")
    if proc.returncode:
        return {"status": "lean_error", "diagnostics": output[-8000:]}
    traces = re.findall(r"RD_TRACE (\{[^\n]*\})", proc.stdout)
    if len(traces) != 1:
        return {"status": "trace_error", "diagnostics": output[-8000:]}
    return {"status": "verified", **json.loads(traces[0])}


def normalize_proof(text: str) -> str:
    """Accept a bare tactic body or a single fenced proof, with an optional leading by."""
    text = text.rsplit("</think>", 1)[-1].strip()
    block = re.fullmatch(r"```(?:lean4?)?\s*\n(.*?)\n```", text, flags=re.DOTALL)
    if block:
        text = block[1].strip()
    if re.match(r"by\b", text):
        return text
    return "by\n" + "\n".join(f"  {line}" for line in text.splitlines())


def pair_metrics(proofs: dict[str, dict]) -> dict:
    """E1 concordance, conditional on successful verification of the whole pair."""
    from reasoning_diversity.metrics.verifier_grounded import compare_distances

    if any(proofs[label]["status"] != "verified" for label in _LABELS):
        return {}
    result = {}
    for feature in ("tactics", "premises"):
        sets = {label: set(proofs[label][feature]) for label in _LABELS}
        if feature == "tactics":
            sets = {label: nodes - _TACTIC_WRAPPERS for label, nodes in sets.items()}
        distances = []
        for left, right in _DISTANCES:
            union = sets[left] | sets[right]
            if not union:
                break
            distances.append(1 - len(sets[left] & sets[right]) / len(union))
        if len(distances) == len(_DISTANCES):
            result[feature] = compare_distances(*distances)
    return result


def average_metric(rows: list[dict], feature: str) -> dict:
    """Report the observed concordance and its denominator."""
    scores = [row["metrics"][feature]["concordance"] for row in rows if feature in row["metrics"]]
    return {"pairs": len(scores), "concordance": mean(scores) if scores else None}


def smoke(mathlib_dir: str, timeout: int) -> None:
    """Check the positive trace and reject invalid, admitted and command-shaped proofs."""
    statement = "∀ n : ℕ, n + 0 = n"
    result = verify(mathlib_dir, timeout, statement, "by\n  intro n\n  exact Nat.add_zero n")
    if (
        result["status"] != "verified"
        or "Nat.add_zero" not in result["premises"]
        or not result["tactics"]
    ):
        raise RuntimeError(f"Lean positive smoke failed: {result}")
    for proof in (
        "by\n  exact True.intro",
        "by\n  sorry",
        "by\n  exact sorryAx _ false",
        "by\n  intro n\n  exact Nat.add_zero n\naxiom injected : False",
    ):
        result = verify(mathlib_dir, timeout, statement, proof)
        if result["status"] != "lean_error":
            raise RuntimeError(f"Lean negative smoke failed for {proof!r}: {result}")


if __name__ == "__main__":
    import sys

    smoke(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MATHLIB_DIR, 180)
    print("Lean smoke passed")
