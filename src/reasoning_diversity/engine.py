"""Генерация через vLLM: движок держит загруженную модель, параметры сэмплирования — отдельно.

Один движок обслуживает несколько проходов без перезагрузки весов: основной прогон
(n сэмплов) и жадный (для pass@1 в Potential@k), или извлечение шагов для RPD.
"""

from dataclasses import dataclass
from typing import Any

from reasoning_diversity.records import Completion, Problem, ProblemSamples


@dataclass
class SamplingConfig:
    """Параметры одного прохода генерации."""

    n: int = 1
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    max_new_tokens: int = 4096
    # 0 — только logprob сэмплированного токена (для оценки энтропии); None — не просить
    logprobs: int | None = 0


class VLLMEngine:
    """Обёртка над ``vllm.LLM``; модель грузится при создании."""

    def __init__(
        self,
        model: str,
        dtype: str = "bfloat16",
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.9,
        seed: int = 0,
        logprobs_mode: str = "processed_logprobs",
        extra_args: dict[str, Any] | None = None,
    ) -> None:
        """Загрузить модель.

        Args:
            model: Модель на HF Hub или локальный путь.
            dtype: Тип весов.
            max_model_len: Окно контекста (промпт + генерация).
            gpu_memory_utilization: Доля памяти GPU под веса и KV-кэш.
            seed: Сид генерации.
            logprobs_mode: Какие logprobs отдаёт vLLM, а значит, что меряет энтропия
                (``mean_nll``). ``raw_logprobs`` — по распределению модели до температуры и
                top-p/top-k: при T ≠ 1 это кросс-энтропия, а не энтропия;
                ``processed_logprobs`` — по распределению, из которого реально сэмплировали.
            extra_args: Прочие аргументы ``vllm.LLM`` (например, ``enforce_eager: true``
                экономит память на маленьких GPU, ``tensor_parallel_size`` — несколько GPU).
        """
        from vllm import LLM  # ty: ignore[unresolved-import]

        self.llm = LLM(
            model=model,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            logprobs_mode=logprobs_mode,
            **(extra_args or {}),
        )
        self.max_model_len = max_model_len
        self.seed = seed

    @property
    def tokenizer(self) -> Any:
        """Токенизатор модели."""
        return self.llm.get_tokenizer()

    def _params(self, sampling: SamplingConfig) -> Any:
        from vllm import SamplingParams  # ty: ignore[unresolved-import]

        return SamplingParams(
            n=sampling.n,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            max_tokens=sampling.max_new_tokens,
            seed=self.seed,
            logprobs=sampling.logprobs,
        )

    def generate(
        self, problems: list[Problem], prompts: list[str], sampling: SamplingConfig
    ) -> list[ProblemSamples]:
        """Сгенерировать ``sampling.n`` сэмплов на каждую задачу.

        Args:
            problems: Задачи.
            prompts: Готовые промпты, по одному на задачу.
            sampling: Параметры прохода.

        Returns:
            Сэмплы по задачам, ещё без проверки ответов.
        """
        outputs = self.llm.generate(prompts, self._params(sampling))
        results = []
        for problem, output in zip(problems, outputs, strict=True):
            completions = []
            for out in output.outputs:
                num_tokens = len(out.token_ids)
                mean_nll = (
                    -out.cumulative_logprob / num_tokens
                    if out.cumulative_logprob is not None and num_tokens > 0
                    else None
                )
                completions.append(
                    Completion(
                        text=out.text,
                        num_tokens=num_tokens,
                        mean_nll=mean_nll,
                        finish_reason=out.finish_reason,
                    )
                )
            results.append(ProblemSamples(problem=problem, completions=completions))
        return results

    def chat(
        self,
        conversations: list[list[dict[str, str]]],
        sampling: SamplingConfig,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> list[str]:
        """Ответить на диалоги через chat template модели (по одному ответу на диалог)."""
        outputs = self.llm.chat(
            conversations, self._params(sampling), chat_template_kwargs=chat_template_kwargs
        )
        return [output.outputs[0].text for output in outputs]
