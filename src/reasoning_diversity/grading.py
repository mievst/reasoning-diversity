r"""Проверка ответов на математику через math-verify (HF).

Ответ берётся из последнего ``\boxed{}``: так же его ищут награды в RL (DAPO, Oat-Zero,
SimpleRL) и оценки pass@k в литературе. math-verify сравнивает символьно через sympy,
поэтому «1/2» и «0.5» засчитываются как совпадающие.

По умолчанию math-verify берёт из текста последнее выражение, даже без ``\boxed{}``: у
обрезанного ответа «ответом» становится случайное число из середины рассуждения. Поэтому
режим по умолчанию строгий, а нестрогий (``strict=false``) оставлен для сравнения.
"""

import re
import sys

from math_verify import parse, verify

from reasoning_diversity.records import Completion, ProblemSamples

_BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")


def last_boxed(text: str) -> str | None:
    r"""Содержимое последнего ``\boxed{...}`` (или ``\fbox{...}``) с учётом вложенных скобок.

    Returns:
        Текст внутри скобок или None, если ``\boxed{}`` нет или он не закрыт (обрезан).
    """
    for match in reversed(list(_BOXED.finditer(text))):
        depth = 1
        for i in range(match.end(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[match.end() : i]
    return None


class MathVerifyGrader:
    """Грейдер математических ответов."""

    def __init__(self, timeout: int | None = 5, strict: bool = True) -> None:
        r"""Задать режим и таймаут.

        Args:
            timeout: Секунды на разбор/сравнение. math-verify ограничивает время через
                signal.alarm, которого нет на Windows, — там таймаут отключается.
            strict: Засчитывать только ответ из последнего ``\boxed{}``. Если False —
                как math-verify по умолчанию: последнее выражение где угодно в тексте.
        """
        self.timeout = 0 if sys.platform == "win32" or timeout is None else timeout
        self.strict = strict

    def grade(self, response: str, gold: str) -> tuple[str | None, bool, bool]:
        """Проверить ответ модели.

        Args:
            response: Полный текст ответа модели.
            gold: Эталонный ответ из бенчмарка.

        Returns:
            Извлечённый ответ (или None, если не нашли), флаг верности и флаг того, что
            в ответе есть закрытый ``\\boxed{}``.
        """
        boxed = last_boxed(response)
        if boxed is not None:
            target = "\\boxed{" + boxed + "}"
        elif self.strict:
            return None, False, False
        else:
            target = response
        pred_parsed = parse(target, parsing_timeout=self.timeout)
        if not pred_parsed:
            return None, False, boxed is not None
        gold_parsed = parse(f"${gold}$", parsing_timeout=self.timeout)
        correct = verify(gold_parsed, pred_parsed, timeout_seconds=self.timeout)
        return str(pred_parsed[-1]), bool(correct), boxed is not None

    def grade_completion(self, completion: Completion, gold: str) -> None:
        """Проверить один сэмпл на месте (заполняет ``pred``, ``correct``, ``boxed``)."""
        completion.pred, completion.correct, completion.boxed = self.grade(completion.text, gold)

    def grade_all(self, records: list[ProblemSamples]) -> None:
        """Проверить все сэмплы (и жадный ответ, если подгружен) на месте."""
        for record in records:
            for completion in record.completions:
                self.grade_completion(completion, record.problem.answer)
            if record.greedy is not None:
                self.grade_completion(record.greedy, record.problem.answer)
