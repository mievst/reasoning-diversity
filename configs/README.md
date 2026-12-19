# Конфиги (Hydra)

Начинайте с [config.yaml](config.yaml). Команда `rd-run name=...` читает одноимённый файл
в `experiment/` и запускает его этапы. Последовательности для
[approaches](pipeline/approaches.yaml) и [волн DAPO](pipeline/dapo.yaml) лежат в `pipeline/`.
Файлы в `stage/` задают параметры отдельных команд
и подключают переиспользуемые компоненты из `model/`, `benchmark/`, `metrics/` и других групп.
Компоненты с `_target_` собираются через `hydra.utils.instantiate`.

```bash
uv run rd-run name=approaches                                    # показать этапы и команды
uv run rd-run name=approaches dry_run=false                       # от сэмплов до теста парафразов
uv run rd-run name=approaches 'stages=[concordance]' run_dir=experiments/<прогон> dry_run=false
uv run rd-run name=dapo_wave1 out_dir=experiments/dapo_wave1 dry_run=false
uv run rd-run name=e1 run_dir=experiments/<прогон_approaches> dry_run=false
```

Для полного прогона `out_dir` задаёт папку результатов. `run_dir` указывает на
существующие сэмплы. У E1 результаты по умолчанию записываются в отдельный прогон
в `experiments/`. `replay_mode=manual` запускает проверку ручных планов без сэмплов.

## Команды отдельных этапов

| Шаг | Команда | Конфиг | Что пишет в папку прогона |
|---|---|---|---|
| Скачать модели и данные заранее | `uv run rd-prefetch [--dry-run]` | `experiment/`, `stage/steps.yaml`, каталоги компонентов | кэш HF (`HF_HOME`) |
| Семплирование (GPU) | `uv run rd-sample` | `stage/sample.yaml` | `samples.jsonl`, `greedy.jsonl`, `meta.json` |
| Разметка через LLM (GPU) | `uv run rd-steps run_dir=...` | `stage/steps.yaml` | `steps.jsonl`, `code.jsonl` |
| Метрики | `uv run rd-evaluate run_dir=...` | `stage/evaluate.yaml` | `per_problem.parquet`, `results.json` |
| Корреляции и сравнение «до → после» | `uv run rd-correlate root=...` | `stage/correlate.yaml` | `<root>/analysis/` |
| Concordance мер на наборах с известным числом подходов | `uv run rd-approaches run_dir=...` | `stage/approaches.yaml` | `concordance.csv`, `concordance_per_problem.parquet`, `concordance.json` |
| Проверка reader и экстрактора (GPU) | `uv run rd-run name=e1 run_dir=...` | `stage/replay_diagnostics.yaml` | `replay.jsonl` при `dry_run=false` |

Метрики считаются только по сохранённым артефактам — новую метрику можно посчитать на
старых сэмплах. Метрика, которой не хватает артефакта (`greedy`, `steps`, `logprobs`),
пропускается с предупреждением. Единственная метрика, которой нужна сама модель, —
энтропия: её оценка (`mean_nll`) пишется при семплировании.

## Группы

| Группа | Что | Класс |
|---|---|---|
| `benchmark/` | бенчмарк с HF Hub, включая задачи × планы Lee et al. | `sampling.benchmarks` |
| `model/` | карточка модели: путь, окно, лимит ответа, линия обучения (`family`, `stage`) и свой промпт | — (данные) |
| `prompt/` | шаблон промпта из карточки модели в `model.prompt` | `sampling.prompts.PromptTemplate` |
| `sampling/`, `greedy/` | параметры прохода генерации | `sampling.engine.SamplingConfig` |
| `grader/` | проверка ответов | `grading.MathVerifyGrader` |
| `encoder/` | модель эмбеддингов (`encoder`, `rpd_encoder`) | `metrics.embedding.SentenceEncoder` |
| `metrics/` | набор метрик: `id: {_target_: ...}` | `metrics.capability.*`, `metrics.diversity.*` |
| `analysis/` | что с чем коррелировать | `analysis.correlations.CorrelationAnalysis` |
| `paired/` | какие метрики сравнивать «до → после» внутри семьи | `analysis.correlations.PairedComparison` |
| `experiment/` | состав эксперимента, ссылка на общие этапы и параметры sweep | — |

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

## Новый эксперимент на готовых сэмплах

Папка с `samples.jsonl` — это датасет, он не меняется. Эксперимент — свой набор метрик и своя
папка результатов, поэтому основной анализ он не перезаписывает. Пример — меры, которым нужна
модель (RPD, код, эмбеддинги; каждая на эмбеддингах — двумя энкодерами):

```bash
uv run rd-steps run_dir=experiments/dapo_wave1      # GPU; steps.jsonl и code.jsonl рядом с сэмплами
uv run rd-evaluate run_dir=experiments/dapo_wave1 out_dir=experiments/llm/dapo_wave1 metrics=llm
uv run rd-correlate root=experiments/llm analysis=llm paired=llm
```

Урезанные варианты по умолчанию (2026-11-17, ради времени на одной A100), полные — отдельными
конфигами:

| Что | По умолчанию | Полный вариант |
|---|---|---|
| Волна 3 (ризонеры) | `dapo_wave3`: 5 моделей с парой «до → после», n = 16 | `uv run rd-waves dapo_wave3_full`: 9 моделей, n = 64 |
| Сэмплов на задачу в `rd-steps` и `metrics=llm` | `annotate: lite` — 8 | `annotate=full` — 16, во всех трёх командах |

Новая мера: `metrics/<имя>.yaml`, `analysis/<имя>.yaml` и `paired/<имя>.yaml`, те же три команды
(`rd-steps` — только если мере нужна разметка LLM; новая разметка — `annotator/<имя>.yaml` и
класс-наследник `annotation.steps.Annotator`).

Новая модель, бенчмарк, промпт или метрика — новый yaml в своей группе (для метрики —
ещё класс-наследник `ProblemMetric`). Итоговый конфиг каждого шага Hydra кладёт в папку
прогона (`.hydra/`, `.hydra_steps/`, `.hydra_evaluate/`).
