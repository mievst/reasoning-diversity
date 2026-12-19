"""Генерация через vLLM: движок держит загруженную модель, параметры сэмплирования — отдельно.

Один движок обслуживает несколько проходов без перезагрузки весов: основной прогон
(n сэмплов) и жадный (для pass@1 в Potential@k), или извлечение шагов для RPD.
"""

import zlib
from dataclasses import dataclass
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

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
    enable_thinking: bool = False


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
        extra_args: dict[str, Any] | DictConfig | None = None,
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

        if isinstance(extra_args, DictConfig):
            extra_args = cast("dict[str, Any]", OmegaConf.to_container(extra_args, resolve=True))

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

    def _params(self, sampling: SamplingConfig, **overrides: Any) -> Any:
        from vllm import SamplingParams  # ty: ignore[unresolved-import]

        params = {
            "n": sampling.n,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "max_tokens": sampling.max_new_tokens,
            "seed": self.seed,
            "logprobs": sampling.logprobs,
        }
        return SamplingParams(**(params | overrides))

    def extend(
        self, records: list[ProblemSamples], prompts: list[str], sampling: SamplingConfig
    ) -> int:
        """Дописать обрезанные по длине ответы до ``sampling.max_new_tokens`` (на месте).

        Сэмплирование авторегрессионное, поэтому продолжение с того же префикса с теми же
        параметрами даёт то же распределение, что генерация сразу с большим лимитом.
        Префикс токенизируется заново из текста; на стыке токенизация может разойтись с
        исходной, влияние пренебрежимо. У каждого ответа свой сид.

        Returns:
            Сколько ответов дописывали.
        """
        todo = [
            (completion, prompt, f"{self.seed}/{record.problem.id}/{i}")
            for record, prompt in zip(records, prompts, strict=True)
            for i, completion in enumerate(record.completions)
            if completion.finish_reason == "length"
            and completion.num_tokens < sampling.max_new_tokens
        ]
        if not todo:
            return 0
        params = [
            self._params(
                sampling,
                n=1,
                max_tokens=sampling.max_new_tokens - completion.num_tokens,
                seed=zlib.crc32(key.encode()),
            )
            for completion, _, key in todo
        ]
        outputs = self.llm.generate([prompt + c.text for c, prompt, _ in todo], params)
        for (completion, _, _), output in zip(todo, outputs, strict=True):
            out = output.outputs[0]
            added = len(out.token_ids)
            total = completion.num_tokens + added
            if completion.mean_nll is not None and out.cumulative_logprob is not None and total:
                completion.mean_nll = (
                    completion.mean_nll * completion.num_tokens - out.cumulative_logprob
                ) / total
            completion.text += out.text
            completion.num_tokens = total
            completion.finish_reason = out.finish_reason
        return len(todo)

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

    def chat_samples(
        self,
        prompts: list[str],
        sampling: SamplingConfig,
        *,
        full_context: bool = False,
        json_schema: dict | None = None,
    ) -> list[list[Completion]]:
        """Все независимые попытки на каждый промпт с причиной завершения."""
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        # При max_tokens=None vLLM сам вычитает длину промпта из размера окна.
        max_tokens = None if full_context else sampling.max_new_tokens
        overrides: dict[str, Any] = {"max_tokens": max_tokens}
        if json_schema is not None:
            from vllm.sampling_params import StructuredOutputsParams  # ty: ignore[unresolved-import]

            overrides["structured_outputs"] = StructuredOutputsParams(json=json_schema)
        outputs = self.llm.chat(
            conversations,
            self._params(sampling, **overrides),
            chat_template_kwargs={"enable_thinking": sampling.enable_thinking},
        )
        return [
            [
                Completion(
                    text=sample.text,
                    num_tokens=len(sample.token_ids),
                    mean_nll=None,
                    finish_reason=sample.finish_reason,
                )
                for sample in output.outputs
            ]
            for output in outputs
        ]
