r"""Проверка ответов на математику через math-verify (HF).

math-verify сам извлекает ответ из \boxed{} / LaTeX и сравнивает символьно через sympy,
поэтому «1/2» и «0.5» засчитываются как совпадающие.
"""

import sys

from math_verify import parse, verify

from reasoning_diversity.records import ProblemSamples


class MathVerifyGrader:
    """Грейдер математических ответов."""

    def __init__(self, timeout: int | None = 5) -> None:
        """Задать таймаут разбора и сравнения.

        Args:
            timeout: Секунды на разбор/сравнение. math-verify ограничивает время через
                signal.alarm, которого нет на Windows, — там таймаут отключается.
        """
        self.timeout = 0 if sys.platform == "win32" or timeout is None else timeout

    def grade(self, response: str, gold: str) -> tuple[str | None, bool]:
        """Проверить ответ модели.

        Args:
            response: Полный текст ответа модели.
            gold: Эталонный ответ из бенчмарка.

        Returns:
            Извлечённый ответ (или None, если не нашли) и флаг верности.
        """
        gold_parsed = parse(f"${gold}$", parsing_timeout=self.timeout)
        pred_parsed = parse(response, parsing_timeout=self.timeout)
        if not pred_parsed:
            return None, False
        correct = verify(gold_parsed, pred_parsed, timeout_seconds=self.timeout)
        return str(pred_parsed[-1]), bool(correct)

    def grade_all(self, records: list[ProblemSamples]) -> None:
        """Проверить все сэмплы на месте (заполняет ``pred`` и ``correct``)."""
        for record in records:
            for completion in record.completions:
                completion.pred, completion.correct = self.grade(
                    completion.text, record.problem.answer
                )
