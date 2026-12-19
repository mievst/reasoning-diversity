"""Разметка сэмплов через LLM (rd-steps): общий проход и сведение решения к шагам для RPD.

``Annotator`` — одна разметка: промпт по сэмплу, разбор ответа, поле ``Completion`` и файл.
Разметки одного запуска делят одну модель (``configs/stage/steps.yaml``). Вторая разметка —
перевод решения в код (``code_translation.py``).

StepExtractor повторяет протокол авторов Reasoning Path Divergence (04_generate_summary.py):
их промпт (rpd_prompt.py), модель Qwen3-14B через chat template, temperature 0.1,
top_p 0.95 (лимит у авторов 2048 токенов, у нас больше — см. configs/annotator). Модель
сначала пишет свободный анализ, затем JSON
`{"logical_steps": [{"step_title", "step_description"}, ...]}` внутри `//boxed{...}`,
поэтому structured outputs тут не используем — они бы убрали этап анализа.
"""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

from reasoning_diversity.annotation.rpd_prompt import RPD_SUMMARY_PROMPT
from reasoning_diversity.records import ANNOTATIONS, Completion, ProblemSamples
from reasoning_diversity.sampling.engine import SamplingConfig, VLLMEngine

log = logging.getLogger(__name__)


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


class Annotator(ABC):
    """Разметка сэмплов через LLM: заполняет поле ``field`` у ``Completion``.

    Args:
        sampling: Параметры генерации.
        enable_thinking: None — дефолт chat template (у Qwen3 рассуждения включены);
            True/False — явно.
        skip_truncated: Не размечать сэмплы, обрезанные по длине.
        num_samples: Размечать только первые сколько-то сэмплов задачи; None — все.
    """

    field: ClassVar[str]

    def __init__(
        self,
        sampling: SamplingConfig,
        enable_thinking: bool | None = None,
        skip_truncated: bool = True,
        num_samples: int | None = None,
    ) -> None:
        """Задать параметры разметки."""
        self.sampling = sampling
        self.enable_thinking = enable_thinking
        self.skip_truncated = skip_truncated
        self.num_samples = num_samples

    @property
    def filename(self) -> str:
        """Файл разметки рядом с samples.jsonl."""
        return ANNOTATIONS[self.field]

    @abstractmethod
    def prompt(self, record: ProblemSamples, completion: Completion) -> str:
        """Сообщение пользователя для одного сэмпла."""

    @abstractmethod
    def parse(self, text: str) -> Any:
        """Значение поля из ответа модели; None — не разобралось."""

    def finalize(self, items: list[tuple[ProblemSamples, Completion]], values: list) -> list:
        """Обработать разобранные значения пачкой (по умолчанию — как есть)."""
        del items
        return values

    def annotate(self, engine: VLLMEngine, records: list[ProblemSamples]) -> None:
        """Разметить сэмплы на месте.

        Пропущенные сэмплы (обрезанные, слишком длинные для окна модели) и ответы, которые
        не разобрались, остаются с None.
        """
        tokenizer = engine.tokenizer
        max_prompt_tokens = engine.max_model_len - self.sampling.max_new_tokens

        items, conversations = [], []
        too_long = 0
        for record in records:
            for completion in record.completions:
                setattr(completion, self.field, None)
            for completion in record.completions[: self.num_samples]:
                if self.skip_truncated and completion.finish_reason == "length":
                    continue
                prompt = self.prompt(record, completion)
                if len(tokenizer.encode(prompt)) > max_prompt_tokens:
                    too_long += 1
                    continue
                items.append((record, completion))
                conversations.append([{"role": "user", "content": prompt}])
        if too_long:
            log.warning("%s: %d сэмплов не влезли в окно модели", self.field, too_long)

        template_kwargs = None
        if self.enable_thinking is not None:
            template_kwargs = {"enable_thinking": self.enable_thinking}
        texts = engine.chat(conversations, self.sampling, template_kwargs)
        values = self.finalize(items, [self.parse(text.strip()) for text in texts])
        for (_, completion), value in zip(items, values, strict=True):
            setattr(completion, self.field, value)


class StepExtractor(Annotator):
    """Сводит каждый сэмпл к 3–5 шагам (протокол авторов RPD) → ``completion.steps``."""

    field = "steps"

    def prompt(self, record: ProblemSamples, completion: Completion) -> str:
        """Промпт авторов RPD."""
        return RPD_SUMMARY_PROMPT.format(
            question_text=record.problem.question, answer_cot=completion.text
        )

    def parse(self, text: str) -> list[str] | None:
        """Описания шагов из ``//boxed{...}``."""
        return parse_steps(text)
