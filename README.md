# Разнообразие рассуждений LLM при обучении

Ресерч-проект ШАД Яндекса.

RL с проверяемой наградой (RLVR, GRPO) поднимает точность с первой попытки, но сужает набор
решений, которые модель вообще пробует, поэтому pass@k при больших k растёт слабо
(Yue et al., 2025). Проект упирается в два вопроса:

1. **Измерение.** Что считать *разным* решением и чем это мерить, чтобы не поощрять просто
   разные формулировки.
2. **Поощрение.** Как учить модель находить несколько разных и *правильных* способов решения.

Разнообразие вмешивается в обучение в трёх местах: отбор данных для SFT, цель RL, инференс.
Карта литературы и конспекты лежат в [papers/](papers/README.md).

## Варианты проекта (гипотезы на обсуждение с куратором)

1. **Сравнение метрик.** При одинаковом RL выяснить, какая метрика разнообразия (отпечаток
   маршрута, схемы мышления, RPD, эмбеддинги, LLM-судья) лучше предсказывает pass@k после RL.
   Расчёт метрик на сэмплах готовых моделей не требует обучения; для проверки предсказания
   нужны RL-прогоны на малой модели. Ближайшая работа — Lee et al., *Are We Measuring
   Strategy or Phrasing?*
2. **Свой способ поощрять разнообразие.** Своё слагаемое или отбор, сравнение с
   Diversity-Aware PO, DiScO и SetPO по одному протоколу и на нескольких сидах.
   Самый затратный вариант.
3. **Перенос с математики на код.** Сохраняются ли выводы на кодовых бенчмарках.

Свои идеи сверх трёх вариантов — в [papers/hypotheses.md](papers/hypotheses.md)
(H1: переписывать ризонинг в код и мерить разнообразие кодовыми мерами; H2: награда за
лаконичность и её влияние на разнообразие и pass@k при больших k; H3: штраф за длину
относительно самого короткого решения того же подхода).

### Вопросы на синк

- [ ] День и время синка
- [ ] Вычислительные ресурсы: какой кластер, на какой размер модели рассчитывать
- [ ] Что осталось от проекта летней школы: код, базовые линии, модели
- [ ] Какие бенчмарки приоритетны: математика, код или оба
- [ ] Стек для RL: verl / TRL / OpenRLHF — есть ли предпочтения у команды
- [ ] Трекинг экспериментов: W&B, MLflow или что-то внутреннее

## Структура

```
reasoning-diversity/
├── .devcontainer/            # Dev Container (docker compose + GPU)
├── .github/workflows/ci.yml  # CI: ruff, ty, pytest
├── Dockerfile.dev            # nvidia/cuda + uv, непривилегированный пользователь
├── Makefile                  # Частые команды
├── THIRD_PARTY_NOTICES.md    # Заимствованный код и лицензии (тексты — LICENSES/)
├── docs/plans/               # Планы шагов исследования
├── pyproject.toml / uv.lock  # Зависимости (uv)
├── papers/                   # Карта литературы и конспекты статей
├── src/reasoning_diversity/
│   ├── cli/                  # rd-sample, rd-steps, rd-evaluate, rd-correlate (Hydra), rd-prefetch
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
├── experiments/              # Результаты прогонов: конфиг + метрики + выводы
├── notebooks/                # Исследовательские ноутбуки (выходы чистит nbstripout)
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

venv вынесен из папки проекта, чтобы не конфликтовать с `.venv` на Windows-хосте и не
упираться в медленный bind-mount. Секреты (`HF_TOKEN`, `WANDB_API_KEY`) кладутся в `.env`
(шаблон — `.env.example`), compose подхватит их автоматически.

### Локально (без контейнера)

```bash
uv sync
uv run pytest
```

## Зависимости

Python закреплён в `.python-version` (3.12 — самая безопасная версия для torch / vLLM /
flash-attn). `uv.lock` коммитится всегда.

```bash
uv add <пакет>            # основная зависимость
uv add --dev <пакет>      # dev-зависимость
uv lock --upgrade         # обновить lock
```

Группа `gpu` (vLLM + sentence-transformers) ставится только в контейнере: vLLM есть
лишь под Linux. Без неё работают тесты и все метрики, кроме эмбеддинговых. Стек для RL
(verl / TRL) пока не добавлен — выберем после встречи с куратором под доступное железо.

## Пайплайн: сэмплы → (шаги) → метрики → корреляции

Компоненты — классы, которые Hydra собирает из конфигов (`_target_`), эксперимент — yaml.
Шаги связаны только файлами в папке прогона, поэтому метрики пересчитываются на готовых
сэмплах без повторной генерации — это и нужно для сравнения метрик (вариант проекта 1).
Подробно — [configs/README.md](configs/README.md).

```bash
# 0. Объём трафика (~485 GB с HF Hub); без --dry-run — скачать всё заранее. Если диска
#    мало, не нужно: rd-sample качает модель сам, weights.cleanup=true удаляет её после
uv run rd-prefetch --dry-run
# 1. GPU: n сэмплов + жадный проход на модель, sweep по моделям из эксперимента
uv run rd-sample experiment=dapo_debug
# 2. GPU, только для RPD: LLM сводит каждый сэмпл к 3–5 шагам (в статье Qwen3-14B)
uv run rd-steps run_dir=experiments/<прогон>
# 3. Метрики по всем прогонам sweep-а → per_problem.parquet + results.json
uv run rd-evaluate run_dir=experiments/<sweep> metrics=dapo
# 4. Анализ: корреляции разнообразия с pass@k / Potential@k (вопрос Б) и
#    изменения метрик «до → после» внутри линий обучения (вопрос А)
uv run rd-correlate root=experiments/<sweep>
```

Текущий шаг исследования — [docs/plans/01-diversity-vs-potential.md](docs/plans/01-diversity-vs-potential.md).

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
| `rpd_score`, `rpd_mean` | Reasoning Path Divergence: эмбеддинги отдельных шагов, для каждого шага короткого решения — ближайший шаг длинного; `rpd_score` — оценка задачи из статьи (max по решениям), `rpd_mean` — среднее по парам | `metrics/rpd.py` |

n-граммы и эмбеддинги целых трасс — базовые линии: они меряют в основном формулировки,
а не подходы (Lee et al.). RPD пытается сравнивать именно подходы, но зависит от
качества LLM-экстрактора шагов. RPD повторяет код авторов (промпт скопирован дословно,
расхождения со статьёй — опциями), подробности — в
[конспекте](papers/reasoning-path-divergence.md).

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
