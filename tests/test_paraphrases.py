import json
from typing import cast
from unittest.mock import Mock

import pytest

from reasoning_diversity.analysis.approaches import Concordance
from reasoning_diversity.analysis.paraphrases import (
    END,
    evaluate,
    generate,
    reannotate_code,
    select_pairs,
)
from reasoning_diversity.metrics.diversity import CodeSignature, PairwiseNgram
from reasoning_diversity.records import Completion, Problem, ProblemSamples
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine


@pytest.mark.parametrize(("second_answer", "valid_pairs"), [(2, 1), (3, 0)])
def test_paraphrase_pairs_round_trip(tmp_path, second_answer, valid_pairs):
    class FakeEngine:
        max_model_len = 128

        @property
        def tokenizer(self):
            return self

        def apply_chat_template(self, *_args, **_kwargs):
            return [0]

        def chat(self, conversations, *_args):
            assert len(conversations) == 2
            return [
                f"rewritten solution \\boxed{{2}}\n{END}",
                f"changed \\boxed{{{second_answer}}}\n{END}",
            ]

    records = [
        ProblemSamples(
            Problem(f"task/{i}", "Question", "2", group="task"),
            [Completion(f"solution {i} \\boxed{{2}}", 10, None, "stop", correct=True)],
        )
        for i in range(2)
    ]
    pairs = select_pairs(records, [], limit=40, seed=0)
    assert len(pairs) == 1
    assert pairs[0][0].problem.id != pairs[0][1].problem.id
    path = tmp_path / "paraphrases.jsonl"
    generate(path, cast(VLLMEngine, FakeEngine()), SamplingConfig(max_new_tokens=64), [], pairs)
    details, summary = evaluate(path, records, [PairwiseNgram(n=2)], Concordance())
    assert details["between_originals"].notna().all()
    assert details["between_paraphrases"].notna().sum() == valid_pairs
    assert summary.loc[0, "selected_pairs"] == 1
    assert summary.loc[0, "valid_pairs"] == valid_pairs


def test_reannotate_code_reuses_pair_and_preserves_originals(tmp_path):
    old_code = {"code": "print(2)", "output": "2", "matches": True}
    records = [
        ProblemSamples(
            Problem(f"task/{i}", "question", "2", group="task"),
            [Completion(f"original {i}", 4, None, "stop", code=old_code)],
        )
        for i in range(2)
    ]
    source = tmp_path / "paraphrases.jsonl"
    row = {
        "solutions": [
            {
                "problem_id": f"task/{i}",
                "index": 0,
                "variant": {
                    "text": f"variant {i}",
                    "num_tokens": 4,
                    "mean_nll": None,
                    "finish_reason": "stop",
                    "code": old_code,
                },
            }
            for i in range(2)
        ],
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def annotate(_engine, pending):
        assert [record.completions[0].text for record in pending] == [
            "original 0",
            "original 1",
            "variant 0",
            "variant 1",
        ]
        for record in pending:
            record.completions[0].code = {**old_code, "review_status": "partial"}

    destination = tmp_path / "paraphrases_reviewed.jsonl"
    reannotate_code(source, destination, records, Mock(), Mock(annotate=annotate))
    assert json.loads(source.read_text(encoding="utf-8")) == row
    assert records[0].completions[0].code == old_code
    _, baseline = evaluate(source, records, [CodeSignature()], Concordance())
    _, reviewed = evaluate(destination, records, [CodeSignature()], Concordance())
    assert baseline.loc[0, "valid_pairs"] == 1
    assert reviewed.loc[0, "valid_pairs"] == 0
