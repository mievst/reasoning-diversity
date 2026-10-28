# Литература

Конспект каждой статьи — отдельный файл по шаблону [_template.md](_template.md):
пять вопросов из гида + свои заметки. Сведения в «Что показали» пока взяты из аннотаций —
перепроверить при чтении. arXiv ID, помеченные `TODO`, нужно найти.

**Приоритет:** 1 — читать в первую очередь, 2 — если останется время.

## Базовые работы

| Работа | О чём | Прио | Конспект |
|---|---|---|---|
| DeepSeekMath (arXiv 2402.03300) + DeepSeek-R1 (2501.12948) | GRPO: PPO без критика, преимущество относительно группы сэмплов | 1 | [deepseekmath-grpo.md](deepseekmath-grpo.md) |
| Codex, Chen et al. 2021 (2107.03374) | несмещённая оценка pass@k | 1 | [codex-pass-at-k.md](codex-pass-at-k.md) |
| Yue et al., Does RL Really Incentivize Reasoning Capacity Beyond the Base Model? (NeurIPS 2025) | при больших k базовые модели решают больше уникальных задач, чем RL-модели | 1 | [yue-does-rl-incentivize.md](yue-does-rl-incentivize.md) |
| RL Squeezes, SFT Expands (ICLR 2026) | RL сжимает неверные траектории, SFT расширяет число верных | 2 | [rl-squeezes-sft-expands.md](rl-squeezes-sft-expands.md) |
| A Sober Look at Progress in LM Reasoning | контраргумент: устойчивого коллапса разнообразия при k ≤ 10 нет | 2 | [sober-look.md](sober-look.md) |

## Разнообразие при обучении

| Работа | Стадия | Как определяют разнообразие | Прио | Конспект |
|---|---|---|---|---|
| Selecting Diverse SFT Traces Improves Post-RL Generalization (27 Sep 2026) | отбор данных SFT | отпечаток маршрута решения: частоты, порядок, переходы шагов; правила без вызовов модели | 1 | [selecting-diverse-sft-traces.md](selecting-diverse-sft-traces.md) |
| Reasoning Path Divergence (arXiv 2510.26122, v2 04 Jan 2026) | метрика и отбор данных | LLM сводит решение к ключевым шагам, шаги сопоставляются асимметрично; схема 1PNS | 1 | [reasoning-path-divergence.md](reasoning-path-divergence.md) |
| Diversity-Aware Policy Optimization (NeurIPS 2025) | цель RL | токенная энтропия на верных сэмплах с малым весом λ; метрика Potential@k | 1 | [diversity-aware-po.md](diversity-aware-po.md) |
| Diverse Thinking Schemata, DiScO (08 Jun 2026) | разметка + RL | спецтокены переходов и кандидатов ответа; награда за число и уникальность кандидатов | 1 | [disco.md](disco.md) |
| Hint-Guided Diversified PO, HDPO (02 Oct 2026) | разметка + RL | propose → select → think; холодный старт + RL | 2 | [hdpo.md](hdpo.md) |
| SetPO (01 Feb 2026) | цель RL | эмбеддинги траекторий; бонус к преимуществу на уровне множества траекторий | 2 | [setpo.md](setpo.md) |
| DSDR (23 Feb 2026) | цель RL | двухмасштабная регуляризация разнообразия, согласованная с правильностью | 2 | [dsdr.md](dsdr.md) |
| S2L-PO (24 Jul 2026) | генерация rollout'ов | малая модель той же семьи как «исследователь» для rollout'ов большой | 2 | [s2l-po.md](s2l-po.md) |
| Scalable Power Sampling | инференс, без обучения | заострение распределения сэмплирования | 2 | [scalable-power-sampling.md](scalable-power-sampling.md) |
| Explicit Trajectory Diversity, TJPO | RL для агентов | пользовательские дескрипторы траектории, функционал над их матрицей | 2 | [tjpo.md](tjpo.md) |

## Метрики разнообразия (ближе всего к варианту проекта 1)

| Работа | О чём | Прио | Конспект |
|---|---|---|---|
| Lee et al., Are We Measuring Strategy or Phrasing? (arXiv 2606.29985) | n-граммы и эмбеддинги плохо заменяют разнообразие подходов; LLM-судья, откалиброванный людьми | 1 | [lee-strategy-or-phrasing.md](lee-strategy-or-phrasing.md) |
| Know Thy Reasoner (arXiv 2604.10827) | лексические vs семантические меры на трассах Qwen / OLMo / Nemotron | 2 | [know-thy-reasoner.md](know-thy-reasoner.md) |
| Kang et al., Quagmires in SFT-RL Post-Training (arXiv 2510.01624) | какие метрики до RL предсказывают его исход: pass@large-k и loss на отложенных примерах, R² и Спирмен на сотнях моделей; мер разнообразия нет — главный baseline-предиктор | 1 | — |
| Diverse Reasoning Paths Matter, EquivAug (arXiv 2610.22665) | разнообразие путей после SFT коррелирует с точностью после GRPO (GSM8K, FOLIO), одна метрика | 1 | — |
| Don't Repeat Yourself, DRY-SFT (arXiv 2609.31688) | код: AST-разнообразие базы предсказывает прирост от SFT на покрытие (не RL) | 2 | — |
| DivAlgo (arXiv 2610.19157), Lee et al. 2025 (arXiv 2503.00691) | меры алгоритмического разнообразия кода | 2 | — |

Полный разбор близких работ и вывод по свободе ниши: [related-work-variant1.md](related-work-variant1.md).
Свои гипотезы (например, перевод ризонинга в код ради кодовых мер разнообразия): [hypotheses.md](hypotheses.md).

## Ветка: self-play и генерация задач

Здесь разнообразят задачи, а не стратегии решения одной задачи — это отдельная ось.

| Работа | Что разнообразят | Прио | Конспект |
|---|---|---|---|
| Strategically Diverse Sampling for Self-Training | подходы к решению при построении данных (проверено на коде) | 1 | [strategically-diverse-sampling.md](strategically-diverse-sampling.md) |
| R-Diverse (arXiv 2602.13103) | задачи в self-play; Skill-Aware Measurement через канонический Python-код | 2 | — (см. [H1](hypotheses.md)) |
| Direct Self-Evolving Optimization (DEO) | задачи, отбор по правилу Метрополиса | 2 | — |
| Ornith-1.5 | задачи; релиз-ноут, не статья | 2 | — |
| Towards Understanding Self-play for LLM Reasoning (arXiv 2510.27072) | не открывал | 2 | — |
| Better, Faster: Harnessing Self-Improvement in LRMs (arXiv 2605.24998) | не открывал | 2 | — |

## Сводка подходов к измерению

| Подход | Где | Слабое место |
|---|---|---|
| Покрытие по ответам, pass@k | почти везде | не отличает разные решения от повторов, зависит от k |
| Структурный отпечаток | Selecting Diverse SFT Traces | признаки из текста — может ловить формулировки |
| Счётчики событий | DiScO | накручивается повторением маркеров |
| Эмбеддинги траекторий | SetPO | зависит от модели эмбеддингов, ловит поверхностное |
| Дескрипторы траектории | TJPO | придумываются вручную под задачу |

**Открытый вопрос:** какая из метрик лучше предсказывает рост pass@k после RL?
По «cited by» у Lee et al., Yue et al., RPD и Diversity-Aware PO контролируемого сравнения не нашли
(21 Oct 2026); ближе всего — Selecting Diverse SFT Traces и Kang et al. Подробно — [related-work-variant1.md](related-work-variant1.md).
