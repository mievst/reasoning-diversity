# Third-party notices

## Reasoning Path Divergence

- Источник: https://github.com/fengjujf/Reasoning-Path-Divergence
- Статья: Ju et al., «Reasoning Path Divergence: A New Metric and Curation Strategy to
  Unlock LLM Diverse Thinking», arXiv 2510.26122 (CC BY 4.0)
- Что взято:
  - `src/reasoning_diversity/annotation/rpd_prompt.py` — промпт сведения решения к шагам,
    дословно из `04_generate_summary.py`;
  - `src/reasoning_diversity/annotation/steps.py`, `src/reasoning_diversity/metrics/rpd.py` —
    логика разбора ответа (`extract_boxed_json`), расстояния RPD
    (`calculate_rpd_distance`), оценки задачи и жадного отбора ответов переписаны
    по `utils.py`, `06_select_problems.py`, `07_select_answers.py`.

При публикации: цитировать статью и указать репозиторий авторов.

```
MIT License

Copyright (c) 2025 Feng Ju

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Diversity-Aware Policy Optimization (R1_zero_Div)

- Источник: https://github.com/nigelyaoj/R1_zero_Div
- Статья: Yao et al., «Diversity-Aware Policy Optimization for Large Language Model
  Reasoning», arXiv 2505.23433 (NeurIPS 2025)
- Лицензии: репозиторий — Apache License 2.0
  ([LICENSES/Apache-2.0-R1_zero_Div.txt](LICENSES/Apache-2.0-R1_zero_Div.txt)); папка `eval/`,
  из которой взят файл, несёт свою MIT-лицензию, Copyright (c) 2024 Zhibin Gou
  ([LICENSES/MIT-R1_zero_Div-eval.txt](LICENSES/MIT-R1_zero_Div-eval.txt)). Какая из них
  покрывает именно этот файл, из репозитория неясно, поэтому соблюдаем обе.
- Что взято: `src/reasoning_diversity/metrics/equations.py` — извлечение и чистка уравнений
  для Div-Equ, портировано из `eval/clean_and_find_equ.py` (`check_and_clear_equation`,
  `extract_equations`).
- Изменения: код переписан (функции разделены, убраны отладочные куски и чтение файлов),
  логика сохранена; совпадение с оригиналом проверено на реальных ответах моделей.
  Агрегация Div-Equ по задаче (|уникальные| / |все|) — по формуле из статьи.

При публикации: цитировать статью и указать репозиторий авторов.

## Approach-level diversity (LLM_reasoning_diversity)

- Источник: https://github.com/helmsman12/LLM_reasoning_diversity (MIT License)
- Статья: Lee et al., «Are We Measuring Strategy or Phrasing? The Gap Between Surface- and
  Approach-Level Diversity in LLM Math Reasoning», EMNLP 2026
- Что взято:
  - данные `data/eval.jsonl` (задачи и планы подходов) — скачиваются при запуске с
    закреплённого коммита (`configs/benchmark/approaches.yaml`), в репозиторий не копируются;
  - `src/reasoning_diversity/sampling/benchmarks.py` (`format_hint`) — указание решать по плану,
    сокращённый пересказ системного промпта решателя из `filtering/check_feasible_plans.py`;
  - `src/reasoning_diversity/analysis/approaches.py` — протокол concordance (разд. 4.2 статьи),
    реализован заново по тексту статьи.

При публикации: цитировать статью и указать репозиторий авторов.

```
MIT License

Copyright (c) 2026 ApproachDiversity

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
