.PHONY: help setup setup-gpu smoke format lint typecheck test check lock clean

help:
	@echo "make setup      - установить зависимости (uv sync)"
	@echo "make setup-gpu  - + vLLM и энкодер эмбеддингов (в контейнере)"
	@echo "make smoke      - мини-прогон пайплайна на маленькой модели"
	@echo "make format     - отформатировать код (ruff format + fix)"
	@echo "make lint       - линтер (ruff check)"
	@echo "make typecheck  - проверка типов (ty)"
	@echo "make test       - тесты (pytest)"
	@echo "make check      - lint + format-check + typecheck + test (как в CI)"
	@echo "make lock       - обновить uv.lock"
	@echo "make clean      - удалить кэши"

setup:
	uv sync

setup-gpu:
	uv sync --group gpu

# Проверка пайплайна целиком за пару минут: 10 задач, 8 сэмплов
smoke:
	uv run rd-sample name=smoke benchmark.limit=10 sampling.n=8 greedy=enabled model.max_new_tokens=1024 model.max_model_len=2048
	uv run rd-evaluate run_dir=$$(ls -d experiments/*_smoke | tail -1) ~metrics.embedding ~metrics.rpd

format:
	uv run ruff check --fix .
	uv run ruff format .

lint:
	uv run ruff check .

typecheck:
	uv run ty check src tests

test:
	uv run pytest

check: lint typecheck test
	uv run ruff format --check .

lock:
	uv lock

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache -o -name .venv \) -prune -exec rm -rf {} +
