r"""Перевод решения в Python через LLM (rd-steps) — вход для кодовых мер разнообразия (H1).

LLM переписывает трассу рассуждения в программу, которая повторяет *ход* решения: те же
шаги, тот же метод, те же ошибки. Программа исполняется в отдельном процессе, её последняя
строка вывода сравнивается с ответом трассы (последний ``\boxed{}``) через math-verify.
Совпадение — минимальная проверка верности перевода, которой нет у пересказа шагов (RPD):
код, который до ответа трассы не дошёл, кодовые метрики по умолчанию не берут.

Песочница — это отдельный процесс ``python -I`` во временной папке, с таймаутом, пустым
окружением и (на Linux) лимитами памяти и процессорного времени. От сети и файловой системы
она не изолирует: запускать в контейнере, а не на своей машине.
"""

import ast
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from math_verify import parse, verify

from reasoning_diversity.annotation.steps import Annotator
from reasoning_diversity.grading import last_boxed
from reasoning_diversity.records import Completion, ProblemSamples
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine

log = logging.getLogger(__name__)

CODE_PROMPT = """You are given a math problem and a solution to it written by another model. \
Rewrite the solution as a Python program that follows the SAME approach, step by step.

Rules:
- Mirror the solution's method: one block of code per step of the solution, in the same \
order, each starting with a short comment that names the step. Do not switch to a different \
or simpler method, even if the solution's method is inefficient.
- Compute with the tools the solution itself uses: if it manipulates expressions \
symbolically, use sympy; if it enumerates cases or tries values, write that loop; if it \
applies a closed-form formula, evaluate that formula. Do not brute-force an answer that the \
solution derived analytically.
- If a step is an argument that cannot be computed (a geometric observation, a proof by \
contradiction), write it as a comment and hard-code only the fact that the step establishes.
- Keep the solution's mistakes, if any: the program must reach the same final answer as the \
solution, not the correct one.
- Use only the Python standard library, sympy and numpy. No input, files or network.
- The last line of the program must be print(answer), where answer is the solution's final \
answer: a number, a sympy expression, or a LaTeX string for answers that are not numbers.

Output only the program, in a single ```python code block.

### Problem
{question}

### Solution
{solution}"""

_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_MAX_OUTPUT = 2000  # символов вывода программы, которые храним


def parse_code(text: str) -> str | None:
    """Последний блок кода в ответе (после рассуждений ``<think>``, если они есть)."""
    text = text.rsplit("</think>", 1)[-1]
    blocks = _CODE_BLOCK.findall(text)
    if not blocks or not blocks[-1].strip():
        return None
    return blocks[-1].strip() + "\n"


def _limit_resources(memory_bytes: int, cpu_seconds: int) -> None:  # pragma: no cover
    import resource  # только POSIX

    if sys.platform != "win32":  # для проверки типов на Windows
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))


def run_python(code: str, timeout: float = 10.0, memory_mb: int = 2048) -> str | None:
    """Исполнить программу в отдельном процессе.

    Returns:
        Последняя непустая строка stdout; None — ошибка, таймаут или пустой вывод.
    """
    posix = os.name == "posix"
    preexec = None
    if posix:
        limits = (memory_mb * 2**20, int(timeout) + 1)

        def preexec() -> None:  # pragma: no cover
            _limit_resources(*limits)

    env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    if not posix:  # без SYSTEMROOT Python на Windows не стартует
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                preexec_fn=preexec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1][:_MAX_OUTPUT] if lines else None


def same_answer(output: str, boxed: str, timeout: int = 5) -> bool:
    r"""Совпадает ли вывод программы с ответом трассы (содержимым ``\boxed{}``)."""
    if output.strip() == boxed.strip():
        return True
    timeout = 0 if sys.platform == "win32" else timeout
    gold = parse("\\boxed{" + boxed + "}", parsing_timeout=timeout)
    pred = parse(output, parsing_timeout=timeout) or parse(f"${output}$", parsing_timeout=timeout)
    return bool(gold and pred and verify(gold, pred, timeout_seconds=timeout))


def _prints_literal(code: str) -> bool:
    """Найти прямую печать константы, в том числе через присваивание."""
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError, RecursionError):
        return False
    if not body or not isinstance(body[-1], ast.Expr):
        return False
    call = body[-1].value
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != "print"
        or len(call.args) != 1
    ):
        return False
    value = call.args[0]
    for statement in reversed(body[:-1]):
        if not isinstance(value, ast.Name):
            break
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            if any(isinstance(t, ast.Name) and t.id == value.id for t in targets):
                value = statement.value
                continue
        if any(
            isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id == value.id
            for node in ast.walk(statement)
        ):
            return False
    return isinstance(value, ast.Constant)


def _parse_review(text: str, code: str) -> dict[str, str]:
    """Разобрать вердикт; отсутствие подтверждения оставляет разметку неполной."""
    if _prints_literal(code):
        return {"status": "partial", "issue": "The program prints a precomputed literal."}
    text = text.rsplit("</think>", 1)[-1].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2].removesuffix("```").strip()
    try:
        result = json.loads(text)
    except ValueError:
        result = None
    if isinstance(result, dict) and all(
        isinstance(result.get(key), str) for key in ("status", "transition", "evidence", "issue")
    ):
        if result["status"] == "partial" and result["issue"].strip():
            return result
        evidence = result["evidence"].strip()
        executable = "\n".join(
            line for line in code.splitlines() if not line.lstrip().startswith("#")
        )
        if (
            result["status"] == "complete"
            and result["transition"].strip()
            and evidence
            and evidence in executable
        ):
            return result
    return {"status": "unreviewed", "issue": "No valid review with code evidence."}


class CodeReview:
    """Перевод, отдельное ревью и ограниченное число правок по замечаниям."""

    def __init__(
        self,
        draft_prompt: str,
        review_prompt: str,
        repair_prompt: str,
        review_sampling: SamplingConfig,
        max_repairs: int = 1,
    ) -> None:
        """Задать промпты и число попыток исправления."""
        if max_repairs < 0:
            raise ValueError("max_repairs must be nonnegative")
        self.draft_prompt = draft_prompt
        self.review_prompt = review_prompt
        self.repair_prompt = repair_prompt
        self.review_sampling = review_sampling
        self.max_repairs = max_repairs

    @staticmethod
    def _chat(
        engine: VLLMEngine,
        prompts: list[str],
        sampling: SamplingConfig,
        thinking: bool | None,
    ) -> list[str]:
        tokenizer = engine.tokenizer
        kwargs = {} if thinking is None else {"enable_thinking": thinking}
        slots, conversations = [], []
        for i, prompt in enumerate(prompts):
            messages = [{"role": "user", "content": prompt}]
            tokens = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=False, **kwargs
            )
            if len(tokens) + sampling.max_new_tokens <= engine.max_model_len:
                slots.append(i)
                conversations.append(messages)
        output = [""] * len(prompts)
        if conversations:
            for i, text in zip(
                slots, engine.chat(conversations, sampling, kwargs or None), strict=True
            ):
                output[i] = text
        return output

    def annotate(
        self, extractor: "CodeExtractor", engine: VLLMEngine, records: list[ProblemSamples]
    ) -> None:
        """Разметить записи и сохранить ревью каждой версии программы."""
        items = []
        for record in records:
            for i, completion in enumerate(record.completions):
                completion.code = None
                if extractor.num_samples is not None and i >= extractor.num_samples:
                    continue
                if not (extractor.skip_truncated and completion.finish_reason == "length"):
                    items.append((record, completion))
        contexts = [
            {"question": record.problem.question, "solution": completion.text}
            for record, completion in items
        ]
        drafts = self._chat(
            engine,
            [self.draft_prompt.format(**ctx) for ctx in contexts],
            extractor.sampling,
            extractor.enable_thinking,
        )
        codes = [parse_code(text) for text in drafts]
        histories: list[list[dict[str, str]]] = [[] for _ in codes]
        pending = [i for i, code in enumerate(codes) if code is not None]
        for attempt in range(self.max_repairs + 1):
            if not pending:
                break
            reviews = self._chat(
                engine,
                [self.review_prompt.format(**contexts[i], code=codes[i]) for i in pending],
                self.review_sampling,
                False,
            )
            repairs = []
            for i, raw in zip(pending, reviews, strict=True):
                code = codes[i]
                assert code is not None
                review = _parse_review(raw, code)
                histories[i].append({"code": code, **review})
                if review["status"] == "partial":
                    repairs.append(i)
            if attempt == self.max_repairs or not repairs:
                break
            revisions = self._chat(
                engine,
                [
                    self.repair_prompt.format(
                        **contexts[i], code=codes[i], issue=histories[i][-1]["issue"]
                    )
                    for i in repairs
                ],
                extractor.sampling,
                extractor.enable_thinking,
            )
            pending = []
            for i, raw in zip(repairs, revisions, strict=True):
                revision = parse_code(raw)
                if revision and revision != codes[i]:
                    codes[i] = revision
                    pending.append(i)

        results = extractor.finalize(items, codes)
        for (_, completion), result, history in zip(items, results, histories, strict=True):
            if result is not None:
                result["review_status"] = history[-1]["status"] if history else "unreviewed"
                result["review_history"] = history
            completion.code = result
        log.info(
            "Перевод с ревью: %d попыток, %d программ, %d совпавших ответов, "
            "%d совпавших ответов с принятым ревью",
            len(items),
            sum(result is not None for result in results),
            sum(bool(result and result["matches"]) for result in results),
            sum(
                bool(result and result["matches"] and result["review_status"] == "complete")
                for result in results
            ),
        )


class CodeExtractor(Annotator):
    """Переводит каждый сэмпл в Python и исполняет → ``completion.code``.

    ``completion.code`` — ``{"code": str, "output": str | None, "matches": bool}``:
    программа, последняя строка её вывода и совпал ли он с ответом трассы.

    Args:
        timeout: Секунды на исполнение одной программы.
        memory_mb: Лимит памяти программы (только Linux).
        workers: Сколько программ исполнять одновременно; None — по числу ядер.
        **kwargs: Общие параметры разметки (``Annotator``).
    """

    field = "code"

    def __init__(
        self,
        timeout: float = 10.0,
        memory_mb: int = 2048,
        workers: int | None = None,
        filename: str = "code.jsonl",
        review: CodeReview | None = None,
        **kwargs: Any,
    ) -> None:
        """Задать параметры исполнения."""
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.workers = workers or os.cpu_count() or 1
        self._filename = filename
        self.review = review
        super().__init__(**kwargs)

    @property
    def filename(self) -> str:
        """Имя файла для выбранного протокола перевода."""
        return self._filename

    def annotate(self, engine: VLLMEngine, records: list[ProblemSamples]) -> None:
        """Перевести решения с настройками выбранного протокола."""
        if self.review is None:
            super().annotate(engine, records)
        else:
            self.review.annotate(self, engine, records)

    def prompt(self, record: ProblemSamples, completion: Completion) -> str:
        """Задача и трасса решения."""
        return CODE_PROMPT.format(question=record.problem.question, solution=completion.text)

    def parse(self, text: str) -> str | None:
        """Программа из ответа."""
        return parse_code(text)

    def finalize(
        self, items: list[tuple[ProblemSamples, Completion]], values: list[str | None]
    ) -> list[dict | None]:
        """Исполнить программы параллельно и сверить вывод с ответом трассы."""

        def run(code: str | None) -> str | None:
            return None if code is None else run_python(code, self.timeout, self.memory_mb)

        with ThreadPoolExecutor(self.workers) as pool:
            outputs = list(pool.map(run, values))
        results: list[dict | None] = []
        # Сверка — в главном потоке: таймауты math-verify работают только в нём
        for (_, completion), code, output in zip(items, values, outputs, strict=True):
            if code is None:
                results.append(None)
                continue
            boxed = last_boxed(completion.text)
            matches = output is not None and boxed is not None and same_answer(output, boxed)
            results.append({"code": code, "output": output, "matches": matches})
        return results
