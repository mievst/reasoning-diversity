# Конфиги (Hydra)

Каждый компонент пайплайна — класс с явными аргументами; его конфиг содержит `_target_`,
и `hydra.utils.instantiate` собирает объект. Эксперимент — это yaml, код не меняется.

## Шаги и корневые конфиги

| Шаг | Команда | Корневой конфиг | Что пишет в папку прогона |
|---|---|---|---|
| Скачать модели и данные заранее | `uv run rd-prefetch [--dry-run]` | `experiment/`, `steps.yaml`, `encoder/`, `benchmark/` | кэш HF (`HF_HOME`) |
| Семплирование (GPU) | `uv run rd-sample` | `sample.yaml` | `samples.jsonl`, `greedy.jsonl`, `meta.json` |
| Шаги для RPD (GPU) | `uv run rd-steps run_dir=...` | `steps.yaml` | `steps.jsonl` |
| Метрики | `uv run rd-evaluate run_dir=...` | `evaluate.yaml` | `per_problem.parquet`, `results.json` |
| Анализ: корреляции (Б) и пары «до → после» (А) | `uv run rd-correlate root=...` | `correlate.yaml` | `<root>/analysis/` |

Метрики считаются только по сохранённым артефактам — новую метрику можно посчитать на
старых сэмплах. Метрика, которой не хватает артефакта (`greedy`, `steps`, `logprobs`),
пропускается с предупреждением. Единственная метрика, которой нужна сама модель, —
энтропия: её оценка (`mean_nll`) пишется при семплировании.

## Группы

| Группа | Что | Класс |
|---|---|---|
| `benchmark/` | бенчмарк с HF Hub | `benchmarks.HFBenchmark` |
| `model/` | карточка модели: путь, окно, лимит ответа, линия обучения (`family`, `stage`) и свой промпт | — (данные) |
| `prompt/` | шаблон промпта (подключается из карточки модели в `model.prompt`) | `prompts.PromptTemplate` |
| `sampling/`, `greedy/` | параметры прохода генерации | `engine.SamplingConfig` |
| `grader/` | проверка ответов | `grading.MathVerifyGrader` |
| `encoder/` | модель эмбеддингов (`encoder`, `rpd_encoder`) | `metrics.embedding.SentenceEncoder` |
| `metrics/` | набор метрик: `id: {_target_: ...}` | `metrics.capability.*`, `metrics.diversity.*` |
| `analysis/` | что с чем коррелировать (вопрос Б) | `analysis.CorrelationAnalysis` |
| `paired/` | какие метрики сравнивать «до → после» внутри семьи (вопрос А) | `analysis.PairedComparison` |
| `experiment/` | готовый эксперимент (`# @package _global_`), обычно sweep по моделям | — |

## Примеры

```bash
# Эксперимент целиком: sweep по моделям, каждая — в свою подпапку
uv run rd-sample experiment=dapo_debug
uv run rd-evaluate run_dir=experiments/<..._dapo_debug> metrics=dapo
uv run rd-correlate root=experiments/<..._dapo_debug>

# Одна модель, быстрая отладка
uv run rd-sample model=qwen2.5_math_1.5b benchmark.limit=20 sampling.n=8 greedy=enabled
uv run rd-sample model=qwen2.5_math_1.5b prompt@model.prompt=boxed_plain   # другой промпт

# Метрики: убрать/поменять отдельные
uv run rd-evaluate run_dir=... ~metrics.embedding ~metrics.rpd
uv run rd-evaluate run_dir=... metrics.rpd.tie=mean rpd_encoder=qwen3_embedding_8b

# Мало диска: каждая модель sweep-а удаляется из кэша после своего прогона
uv run rd-sample experiment=dapo_wave1 weights.cleanup=true
# Sweep упал на середине — продолжить в той же папке, готовые модели пропускаются
uv run rd-sample experiment=dapo_wave1 weights.cleanup=true hydra.sweep.dir=experiments/<папка sweep-а>

# Маленькая GPU: аргументы vllm.LLM из карточки модели
uv run rd-sample model=qwen2.5_math_1.5b +model.engine_args.enforce_eager=true

# Анализ двух sweep-ов вместе (базы в одном, ризонеры в другом)
uv run rd-correlate 'root=[experiments/<zoo>,experiments/<zoo_long>]' hydra.run.dir=experiments/analysis_all

uv run rd-sample experiment=dapo_wave1 --cfg job      # показать итоговый конфиг, не запуская
```

Новая модель, бенчмарк, промпт или метрика — новый yaml в своей группе (для метрики —
ещё класс-наследник `ProblemMetric`). Итоговый конфиг каждого шага Hydra кладёт в папку
прогона (`.hydra/`, `.hydra_steps/`, `.hydra_evaluate/`).
