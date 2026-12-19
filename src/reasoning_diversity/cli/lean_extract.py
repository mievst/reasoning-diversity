"""Standalone proof autoformalization on saved E1 approaches pairs."""

import json
import logging
from collections import Counter
from itertools import batched
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.replay.lean_proof import (
    average_metric,
    normalize_proof,
    pair_metrics,
    smoke,
    verify,
)
from reasoning_diversity.replay.pairs import load_pairs

log = logging.getLogger(__name__)

PROMPT = """Translate the worked solution to a Lean 4 Mathlib proof of the fixed proposition.
Use the mathematical method in the worked solution. Preserve its key intermediate steps.
Write only Lean tactics, optionally starting with by. Do not write theorem declarations,
imports, sorry, admit, native_decide, or metaprogramming. If you cannot translate the
method, return NO_PROOF.

Problem:
{question}

Worked solution:
{solution}

Fixed proposition:
{statement}
"""


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="stage/lean_extract")
def main(cfg: DictConfig) -> None:
    """Formalize the four texts of each selected approaches pair."""
    if not cfg.run_dir:
        raise ValueError("Specify run_dir with saved approaches samples and paraphrases")
    statements = dict(OmegaConf.load(cfg.statements))
    if not statements or any(not isinstance(s, str) or not s.strip() for s in statements.values()):
        raise ValueError("Expected a nonempty mapping from task IDs to Lean propositions")
    jobs = [
        (path.parent, pair)
        for path in sorted(Path(cfg.run_dir).rglob("paraphrases.jsonl"))
        for pair in load_pairs(path.parent, set(statements))
    ]
    missing = statements.keys() - {pair.group for _, pair in jobs}
    if missing:
        raise ValueError(f"Missing complete pairs for statement IDs {sorted(missing)}")
    log.info("Lean pairs by task: %s", dict(Counter(pair.group for _, pair in jobs)))
    if cfg.dry_run:
        return

    smoke(cfg.mathlib_dir, cfg.timeout_seconds)
    out = Path(HydraConfig.get().runtime.output_dir)
    engine = instantiate(cfg.engine)
    sampling = instantiate(cfg.sampling)
    if sampling.n != 1:
        raise ValueError("Lean extraction requires one completion per text")
    rows: list[dict] = []
    with (out / "lean_extracted.jsonl").open("x", encoding="utf-8") as stream:
        for batch in batched(jobs, cfg.batch_size):
            prompts = [
                PROMPT.format(
                    question=pair.question, solution=text, statement=statements[pair.group]
                )
                for _, pair in batch
                for text in pair.texts.values()
            ]
            samples = iter(engine.chat_samples(prompts, sampling))
            for run, pair in batch:
                statement = statements[pair.group]
                proofs = {}
                for label in pair.texts:
                    (completion,) = next(samples)
                    proof = normalize_proof(completion.text)
                    if completion.finish_reason == "length":
                        result = {"status": "truncated"}
                    elif proof.strip() in {"by", "by\n  NO_PROOF"}:
                        result = {"status": "no_proof"}
                    else:
                        result = verify(cfg.mathlib_dir, cfg.timeout_seconds, statement, proof)
                    proofs[label] = {
                        "proof": proof,
                        "raw": completion.text,
                        "finish_reason": completion.finish_reason,
                        **result,
                    }
                row = {
                    "group": pair.group,
                    "source_run": str(run),
                    "refs": pair.refs,
                    "statement": statement,
                    "proofs": proofs,
                    "metrics": pair_metrics(proofs),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
            if next(samples, None) is not None:
                raise RuntimeError("Unexpected additional completions")
    statuses = Counter(proof["status"] for row in rows for proof in row["proofs"].values())
    summary = {
        "pairs": len(rows),
        "attempts": sum(statuses.values()),
        "statuses": dict(statuses),
        "verification_rate": statuses["verified"] / sum(statuses.values()),
        "complete_verified_pairs": sum(
            all(proof["status"] == "verified" for proof in row["proofs"].values()) for row in rows
        ),
        "metrics": {feature: average_metric(rows, feature) for feature in ("tactics", "premises")},
    }
    (out / "lean_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log.info("Lean result: %s", summary)


if __name__ == "__main__":
    main()
