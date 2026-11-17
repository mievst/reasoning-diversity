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

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from math_verify import parse, verify

from reasoning_diversity.grading import last_boxed
from reasoning_diversity.records import Completion, ProblemSamples
from reasoning_diversity.steps import Annotator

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
        **kwargs: Any,
    ) -> None:
        """Задать параметры исполнения."""
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.workers = workers or os.cpu_count() or 1
        super().__init__(**kwargs)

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
