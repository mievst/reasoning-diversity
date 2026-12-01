# Разнообразие рассуждений LLM при обучении

Ресерч-проект ШАД Яндекса. Пайплайн: семплирование ответов моделей на бенчмарке, метрики
разнообразия и pass@k по сэмплам, корреляции между ними и сравнение пар моделей «до → после».

## Структура

```
reasoning-diversity/
├── .devcontainer/            # Dev Container (docker compose + GPU)
├── .github/workflows/ci.yml  # CI: ruff, ty, pytest
├── Dockerfile.dev            # nvidia/cuda + uv, работаем от root
├── Makefile                  # Частые команды
├── THIRD_PARTY_NOTICES.md    # Заимствованный код и лицензии (тексты — LICENSES/)
├── docs/vm-run.md            # Запуск волн на удалённой ВМ
├── pyproject.toml / uv.lock  # Зависимости (uv)
├── src/reasoning_diversity/
│   ├── cli/                  # rd-sample, rd-steps, rd-evaluate, rd-correlate (Hydra), rd-prefetch, rd-waves
│   ├── benchmarks.py         # HFBenchmark
│   ├── prompts.py            # PromptTemplate
│   ├── engine.py             # VLLMEngine, SamplingConfig
│   ├── grading.py            # MathVerifyGrader
│   ├── weights.py            # скачать веса без дублей, удалить после прогона
│   ├── steps.py              # StepExtractor — шаги решений для RPD
│   ├── metrics/              # ProblemMetric и метрики: pass@k, Potential@k, энтропия,
│   │                         #   Div-Equ, n-граммы, эмбеддинги, RPD
│   ├── evaluation.py         # Evaluator → per_problem.parquet + results.json
│   └── analysis.py           # CorrelationAnalysis, PairedComparison
├── configs/                  # Hydra: компоненты с _target_ + эксперименты (см. README там)
├── experiments/              # Результаты прогонов: конфиг и метрики
├── notebooks/                # Ноутбуки (выходы чистит nbstripout)
└── tests/
```

## Начало работы

### Dev Container (основной способ)

Нужны Docker Desktop (с WSL2-бэкендом и NVIDIA Container Toolkit для GPU) и VS Code /
Cursor с расширением Dev Containers.

1. Открыть папку проекта → **Dev Containers: Reopen in Container**.
2. При создании контейнера автоматически выполнится `uv sync --frozen --group gpu` и
   `pre-commit install`.
3. Проверить GPU внутри контейнера: `nvidia-smi`.

Что где живёт в контейнере:

| Путь | Что | Где хранится |
|---|---|---|
| `/workspace` | проект | bind-mount с хоста |
| `/opt/venv` | виртуальное окружение | named volume `venv` |
| `~/.cache/uv` | кэш uv | named volume `uv-cache` |
| `~/.cache/huggingface` | модели и датасеты HF | named volume `hf-cache` |

Секреты (`HF_TOKEN`, `WANDB_API_KEY`) кладутся в `.env`
(шаблон — `.env.example`), compose подхватит их автоматически.

### Локально (без контейнера)

```bash
uv sync
uv run pytest
```

## Зависимости

Python закреплён в `.python-version` (3.12). `uv.lock` хранится в репозитории.

```bash
uv add <пакет>            # основная зависимость
uv add --dev <пакет>      # dev-зависимость
uv lock --upgrade         # обновить lock
```

Группа `gpu` (vLLM + sentence-transformers) ставится только в контейнере: vLLM есть
лишь под Linux. Без неё работают тесты и все метрики, кроме эмбеддинговых. Обучение RL в
проекте не реализовано.

## Пайплайн: сэмплы → (шаги) → метрики → корреляции

Компоненты — классы, которые Hydra собирает из конфигов (`_target_`), эксперимент — yaml.
Шаги связаны только файлами в папке прогона, поэтому метрики пересчитываются на готовых
сэмплах без повторной генерации. Подробно — [configs/README.md](configs/README.md).

```bash
# 0. Объём трафика (~485 GB с HF Hub); без --dry-run — скачать всё заранее. Если диска
#    мало, не нужно: rd-sample качает модель сам, weights.cleanup=true удаляет её после
uv run rd-prefetch --dry-run
# 1. GPU: n сэмплов + жадный проход на модель, sweep по моделям из эксперимента
uv run rd-sample experiment=dapo_debug
# 2. GPU, только для мер из metrics=llm: Qwen3-14B сводит каждый сэмпл к 3–5 шагам (RPD)
#    и переписывает в Python тем же методом (кодовые меры) → steps.jsonl, code.jsonl
uv run rd-steps run_dir=experiments/<прогон>
# 3. Метрики по всем прогонам sweep-а → per_problem.parquet + results.json
uv run rd-evaluate run_dir=experiments/<sweep> metrics=dapo
# 4. Анализ: корреляции разнообразия с pass@k / Potential@k и
#    изменения метрик «до → после» внутри линий обучения
uv run rd-correlate root=experiments/<sweep>
```

Все модели волны подряд: `uv run rd-waves`, запуск на удалённой ВМ: [docs/vm-run.md](docs/vm-run.md).

Метрики считаются внутри задачи по её сэмплам (все или только верные, первые m) и
усредняются по задачам:

| Метрика | Что меряет | Модуль |
|---|---|---|
| `pass@k` | несмещённая оценка (Chen et al., 2021) | `metrics/capability.py` |
| `potential@k` | Potential@k (Diversity-Aware PO): pass@k с весом 1 − pass@1 — потенциальный прирост от RL | `metrics/capability.py` |
| `entropy` | средний −log p сэмплированных токенов — оценка токенной энтропии (= J_div из Diversity-Aware PO) | `metrics/diversity.py` |
| `div_equ` | Div-Equ (Diversity-Aware PO): доля уникальных уравнений в ответах, порт кода авторов | `metrics/equations.py` |
| `distinct_n` | доля уникальных n-грамм в наборе ответов | `metrics/ngram.py` |
| `pairwise_ngram_n` | среднее 1 − Jaccard по парам ответов | `metrics/ngram.py` |
| `embedding_cosine` | среднее косинусное расстояние эмбеддингов целых трасс по парам (EmbeddingGemma 2, окно 8K) | `metrics/embedding.py` |
| `tfidf_n`, `vendi_*`, `compression` | TF-IDF (разреженные векторы), Vendi Score (эффективное число разных ответов), сжатие набора ответов архиватором | `metrics/lexical.py` |
| `unique_answers`, `answer_entropy` | число разных финальных ответов и энтропия их распределения | `metrics/lexical.py` |
| `code_ast`, `code_vendi`, `code_signature`, `code_embedding` | меры по переводам решений в Python (`rd-steps`): расстояние правки AST (как в DRY-SFT), Vendi по эмбеддингам CodeX-SFT (как в DivAlgo), вызовы функций и управляющие конструкции, эмбеддинги кода; по умолчанию только переводы, которые исполнились и дали ответ трассы (`code_match`) | `metrics/program.py`, `code_translation.py` |
| `rpd_score`, `rpd_mean` | Reasoning Path Divergence: эмбеддинги отдельных шагов, для каждого шага короткого решения — ближайший шаг длинного; `rpd_score` — оценка задачи из статьи (max по решениям), `rpd_mean` — среднее по парам | `metrics/rpd.py` |

RPD повторяет код авторов: промпт скопирован дословно, расхождения со статьёй вынесены в
опции (`metrics/rpd.py`, `steps.py`).

## Проверка мер на наборах с известным числом подходов

Протокол Lee et al. (EMNLP 2026, «Are We Measuring Strategy or Phrasing?»): мера должна
ставить набор из k решений n + 1 разных подходов выше набора из n подходов (concordance;
n = 1 — грубое различие, n = 2, 3 — тонкое). Задачи и планы подходов — их датасет
(197 задач из train-части MATH, где все 3–4 плана признаны разными); каждое решение
генерируется по своему плану, поэтому подход решения известен без судьи.

```bash
uv run rd-sample experiment=approaches                     # GPU: 8 решений на (задача, подход)
uv run rd-steps run_dir=experiments/<sweep> annotate=all   # GPU: шаги (RPD) и код для всех решений
uv run rd-approaches run_dir=experiments/<sweep>           # concordance.csv в папке каждой модели
```

Меры — `configs/metrics/approaches.yaml`, протокол — `approaches.py`. Ограничение: модель
может не следовать плану, тогда метка подхода неверна; проверки следования плану нет.

## Чужой код и лицензии

Заимствования из чужих репозиториев перечислены в [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
вместе с текстами лицензий. При публикации — цитировать соответствующие статьи. Конфиги и переопределения — [configs/README.md](configs/README.md).

## Команды

```bash
make help        # список команд
make lint        # ruff check
make format      # ruff format
make typecheck   # ty
make test        # pytest
make check       # всё сразу (как в CI)
make smoke       # мини-прогон пайплайна: 10 задач × 8 сэмплов на Qwen3-0.6B
```

## Эксперименты

Каждый прогон — папка `experiments/YYYY-MM-DD_HH-MM-SS_<имя>/`, её создаёт Hydra вместе
с итоговым конфигом в `.hydra/`. Подробнее — [experiments/README.md](experiments/README.md).
