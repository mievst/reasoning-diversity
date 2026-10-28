"""Сведение решения к ключевым логическим шагам через LLM — вход для RPD.

Повторяет протокол авторов Reasoning Path Divergence (04_generate_summary.py):
их промпт (rpd_prompt.py), модель Qwen3-14B через chat template, temperature 0.1,
top_p 0.95, до 2048 токенов. Модель сначала пишет свободный анализ, затем JSON
`{"logical_steps": [{"step_title", "step_description"}, ...]}` внутри `//boxed{...}`,
поэтому structured outputs тут не используем — они бы убрали этап анализа.
"""

import json
from typing import Any

from reasoning_diversity.engine import SamplingConfig, VLLMEngine
from reasoning_diversity.records import ProblemSamples
from reasoning_diversity.rpd_prompt import RPD_SUMMARY_PROMPT


def extract_boxed_json(text: str) -> Any:
    """Достать JSON из первого `//boxed{...}` по балансу скобок.

    Как `extract_boxed_json` в 04_generate_summary.py авторов (вариант из их utils.py
    с запасным `boxed{` при генерации шагов не используется).

    Args:
        text: Ответ модели.

    Returns:
        Разобранный JSON; None, если блока нет или JSON невалиден.
    """
    marker = "//boxed{"
    start = text.find(marker)
    if start == -1:
        return None
    json_start = start + len(marker) - 1
    depth = 0
    for i in range(json_start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        if depth == 0:
            try:
                return json.loads(text[json_start : i + 1])
            except json.JSONDecodeError:
                return None
    return None


def parse_steps(text: str) -> list[str] | None:
    """Описания шагов из ответа модели.

    Как в коде авторов, эмбеддится только ``step_description``; шаги без описания
    отбрасываются.

    Args:
        text: Ответ модели.

    Returns:
        Описания шагов; None, если ответ не разобрался или шагов с описанием нет
        (такие решения авторы исключают из матрицы расстояний).
    """
    raw = extract_boxed_json(text)
    if not isinstance(raw, dict) or not isinstance(raw.get("logical_steps"), list):
        return None
    steps = [
        step["step_description"].strip()
        for step in raw["logical_steps"]
        if isinstance(step, dict)
        and isinstance(step.get("step_description"), str)
        and step["step_description"].strip()
    ]
    return steps or None


class StepExtractor:
    """Сводит каждый сэмпл к шагам через LLM (протокол авторов RPD)."""

    def __init__(
        self,
        engine: VLLMEngine,
        sampling: SamplingConfig,
        enable_thinking: bool | None = None,
        skip_truncated: bool = True,
    ) -> None:
        """Задать модель и параметры извлечения.

        Args:
            engine: Движок с моделью-экстрактором (в статье Qwen3-14B).
            sampling: Параметры генерации (у авторов T = 0.1, top_p = 0.95, 2048 токенов).
            enable_thinking: None — дефолт chat template, как у авторов (у Qwen3 рассуждения
                включены); True/False — явно.
            skip_truncated: Не размечать сэмплы, обрезанные по длине.
        """
        self.engine = engine
        self.sampling = sampling
        self.enable_thinking = enable_thinking
        self.skip_truncated = skip_truncated

    def extract(self, records: list[ProblemSamples]) -> None:
        """Заполнить ``completion.steps`` у всех сэмплов.

        Пропущенные сэмплы (обрезанные, слишком длинные для окна модели) и ответы, которые
        не разобрались, остаются с ``steps = None`` и в RPD не входят.
        """
        tokenizer = self.engine.tokenizer
        max_prompt_tokens = self.engine.max_model_len - self.sampling.max_new_tokens

        targets, conversations = [], []
        for record in records:
            for completion in record.completions:
                if self.skip_truncated and completion.finish_reason == "length":
                    continue
                prompt = RPD_SUMMARY_PROMPT.format(
                    question_text=record.problem.question, answer_cot=completion.text
                )
                if len(tokenizer.encode(prompt)) > max_prompt_tokens:
                    continue
                targets.append(completion)
                conversations.append([{"role": "user", "content": prompt}])

        template_kwargs = None
        if self.enable_thinking is not None:
            template_kwargs = {"enable_thinking": self.enable_thinking}
        texts = self.engine.chat(conversations, self.sampling, template_kwargs)
        for completion, text in zip(targets, texts, strict=True):
            completion.steps = parse_steps(text.strip())
