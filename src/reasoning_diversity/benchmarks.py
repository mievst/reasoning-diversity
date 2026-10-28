"""Бенчмарки с HF Hub."""

from reasoning_diversity.records import Problem


class HFBenchmark:
    """Бенчмарк из датасета на HF Hub с настраиваемыми полями."""

    def __init__(
        self,
        name: str,
        path: str,
        split: str,
        question_field: str = "problem",
        answer_field: str = "answer",
        id_field: str = "id",
        limit: int | None = None,
    ) -> None:
        """Описать бенчмарк.

        Args:
            name: Короткое имя (для имён прогонов и таблиц).
            path: Датасет на HF Hub.
            split: Сплит.
            question_field: Поле с условием.
            answer_field: Поле с эталонным ответом.
            id_field: Поле с идентификатором задачи.
            limit: Взять только первые ``limit`` задач (для отладки).
        """
        self.name = name
        self.path = path
        self.split = split
        self.question_field = question_field
        self.answer_field = answer_field
        self.id_field = id_field
        self.limit = limit

    def load(self) -> list[Problem]:
        """Загрузить задачи."""
        from datasets import load_dataset

        ds = load_dataset(self.path, split=self.split)
        if self.limit is not None:
            ds = ds.select(range(min(self.limit, len(ds))))
        return [
            Problem(
                id=str(row[self.id_field]),
                question=str(row[self.question_field]),
                answer=str(row[self.answer_field]),
            )
            for row in ds
        ]
