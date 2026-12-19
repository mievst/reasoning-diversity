# Результаты экспериментов

[Ревью и ограничения](../docs/review.md) · [Итог E1](../docs/e1-summary.md) · [Протоколы](../configs/README.md)

## Пересчёт на CPU

Из корня чистой копии с Python 3.12 и uv выполните

```bash
uv sync --frozen
uv run --frozen rd-run name=e1_audit dry_run=false
```

Команда читает [компактный срез](e1_full_run/audit_inputs.json) и сохраняет `audit_summary.json` в новой папке `experiments/*_e1_audit/`. [Эталон пересчёта](e1_full_run/audit_summary.json) и [исходный отчёт](e1_full_run/e1_summary.json) хранятся отдельно. Веса моделей и тексты решений не требуются.

Одна строка среза соответствует одной из 53 задач с полными попытками. Поле `refs` хранит ID и индексы исходных решений. В `correct` находятся четыре бинарные оценки по каждому плану и варианту. В `rpd` записаны расстояния в порядке A–A′, B–B′, A–B, A′–B′. Из них заново вычисляются concordance, парные интервалы и покрытие. Лексические баллы по задаче хранятся в `text1`, `text2`, `steps1`. В `alternative` они усреднены по другим ответам на те же промпты. Поле `pairs` показывает число таких комбинаций.

Срез позволяет проверить агрегацию. Для проверки самих эмбеддингов, разметки ответов и лексических расстояний нужны исходные данные. Если локально есть `panel.json`, `replay.jsonl`, `rpd_comparison.jsonl` и указанные в панели прогоны с `samples.jsonl` и `steps.jsonl`, срез можно собрать заново командой

```bash
uv run --frozen rd-run name=e1_audit run_dir=experiments/e1_full_run dry_run=false
```

## Что сохранено

| Эксперимент | Материалы |
|---|---|
| Wave 1 | [Модели](dapo_wave1/analysis/models.csv), [сравнение до и после обучения](dapo_wave1/analysis/paired.csv), метрики по задачам в `per_problem.parquet` |
| Approaches | [Выводы](approaches-findings.md), таблицы и число побед по задачам для [4B](2026-11-20_13-35-21_approaches/qwen3.5_4b/concordance.csv) и [9B](2026-11-20_13-35-21_approaches/qwen3.5_9b/concordance.csv) |
| Пилот E1 | [Ретроспективная разметка выполнения операций](2026-12-10_14-33-42-574132_e1_approaches/method_audit.json) |
| Полный E1 | [Сравнение VGRD и RPD](e1_full_run/e1_summary.json), [математические обоснования](e1_full_run/coverage-ceiling.md), [аудит трасс](e1_full_run/exact-signatures-audit.md) |
| Lean | [Сводка](2026-12-16_15-48-43-166375_e1_lean/lean_summary.json) и [разбор пилота](../docs/e1-lean.md) |

Сырые тексты, журналы, архивы, веса и локальные настройки исключены из Git. Исторические метаданные описывают состояние на момент генерации, включая незакоммиченные изменения. Для новых прогонов используйте [текущие конфиги](../configs/README.md) и отдельную папку результатов. Повторная генерация может изменить состав пригодных пар.
