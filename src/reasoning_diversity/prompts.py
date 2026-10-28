"""Сборка промптов: шаблон задачи + (опционально) chat template модели."""

from typing import Any


class PromptTemplate:
    """Промпт из шаблона ``template`` с полем ``{question}``.

    Базовым моделям без chat template подаём текст как есть; остальным — через
    ``tokenizer.apply_chat_template`` с опциональным системным сообщением.
    """

    def __init__(
        self,
        template: str,
        system: str | None = None,
        use_chat_template: bool = True,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Задать шаблон.

        Args:
            template: Шаблон пользовательского сообщения для ``str.format`` с ``{question}``.
            system: Системное сообщение; None — без него.
            use_chat_template: Оборачивать ли в chat template модели.
            chat_template_kwargs: Доп. аргументы chat template (например,
                ``enable_thinking: false`` для Qwen3).
        """
        self.template = template
        self.system = system
        self.use_chat_template = use_chat_template
        self.chat_template_kwargs = dict(chat_template_kwargs or {})

    def build(self, question: str, tokenizer: Any = None) -> str:
        """Промпт для одной задачи."""
        text = self.template.format(question=question)
        if not self.use_chat_template:
            return text if self.system is None else f"{self.system}\n\n{text}"
        messages = [{"role": "user", "content": text}]
        if self.system is not None:
            messages.insert(0, {"role": "system", "content": self.system})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
        )

    def build_all(self, questions: list[str], tokenizer: Any = None) -> list[str]:
        """Промпты для списка задач."""
        return [self.build(q, tokenizer) for q in questions]
