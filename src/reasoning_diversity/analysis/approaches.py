"""Отличает ли мера разнообразия наборы решений с разным числом подходов (concordance).

Протокол Lee et al. (EMNLP 2026, «Are We Measuring Strategy or Phrasing?», разд. 4.2):
для задачи берутся два набора по ``k`` верных решений — ``S_high`` из ``n + 1`` разных
подходов и ``S_low`` из ``n`` (решения поровну по подходам, насколько делится); мера
угадала, если D(S_high) > D(S_low). Concordance задачи — доля угаданных из ``repeats``
пар, по мере — среднее по задачам. Уровень ``n`` (tier): 1 — «один подход против двух»
(грубое различие), 2 и 3 — добавить ещё один подход к уже разнообразному набору.

У авторов метки подходов даёт судья GPT-5.2 по свободным сэмплам. Здесь — построение:
каждое решение сгенерировано по своему плану (``benchmarks.ApproachBenchmark``,
mode=approach), подход решения — план, по которому его просили решать.

Все меры считаются на одних и тех же парах наборов: в пул задачи попадают только верные
дописанные решения, на которых определены все меры (есть шаги для RPD, перевод в код и т.п.).
"""

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from reasoning_diversity.analysis.evaluation import available_artifacts, encoder_of
from reasoning_diversity.metrics.base import ProblemMetric
from reasoning_diversity.metrics.embedding import release_models
from reasoning_diversity.records import Completion, Problem, ProblemSamples

log = logging.getLogger(__name__)


@dataclass
class ApproachPool:
    """Решения одной задачи, разложенные по подходам."""

    group: str
    problem: Problem
    solutions: dict[str, list[Completion]]


@dataclass
class SetPair:
    """Пара наборов одного уровня: в ``high`` подходов на один больше, чем в ``low``."""

    group: str
    tier: int
    high: list[Completion]
    low: list[Completion]


class CachedEncoder:
    """Энкодер с кэшем по тексту: одни и те же решения входят во многие наборы."""

    def __init__(self, encoder: Any) -> None:
        """Обернуть энкодер (объект с ``encode`` и ``model_name``)."""
        self.encoder = encoder
        self.model_name = encoder.model_name
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        """Эмбеддинги текстов; новые тексты кодируются одним батчем."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self._cache.update(zip(missing, self.encoder.encode(missing), strict=True))
        return np.stack([self._cache[t] for t in texts])


def balanced_counts(k: int, num_approaches: int) -> list[int]:
    """Сколько решений взять от каждого подхода: ``k`` поровну, остаток — первым."""
    base, rest = divmod(k, num_approaches)
    return [base + (i < rest) for i in range(num_approaches)]


def draw_set(
    pool: ApproachPool, num_approaches: int, k: int, rng: np.random.Generator
) -> list[Completion] | None:
    """Набор из ``k`` решений ``num_approaches`` разных подходов; None — не хватает решений."""
    counts = balanced_counts(k, num_approaches)
    candidates = sorted(a for a, s in pool.solutions.items() if len(s) >= counts[0])
    if len(candidates) < num_approaches:
        return None
    chosen = rng.choice(len(candidates), size=num_approaches, replace=False)
    out = []
    for count, idx in zip(counts, chosen, strict=True):
        solutions = pool.solutions[candidates[idx]]
        out += [solutions[i] for i in rng.choice(len(solutions), size=count, replace=False)]
    return out


def build_pools(records: list[ProblemSamples], metrics: list[ProblemMetric]) -> list[ApproachPool]:
    """Пулы решений по задачам: верные, дописанные, пригодные для всех ``metrics``.

    Пригодность для меры — решение проходит её ``select`` (у RPD — есть шаги, у кодовых
    мер — перевод с совпавшим ответом).
    """
    groups: dict[str, dict[str, list[Completion]]] = defaultdict(dict)
    problems: dict[str, Problem] = {}
    for record in records:
        group = record.problem.group
        if group is None:
            raise ValueError(
                f"у задачи {record.problem.id} нет group: нужны сэмплы ApproachBenchmark "
                "в режиме approach"
            )
        problems.setdefault(group, record.problem)
        solutions = []
        for c in record.completions:
            if not c.correct or c.finish_reason == "length":
                continue
            single = ProblemSamples(record.problem, [c])
            if all(m.select(single) for m in metrics):
                solutions.append(c)
        groups[group][record.problem.id] = solutions
    return [ApproachPool(g, problems[g], solutions) for g, solutions in groups.items()]


def draw_pairs(
    pools: list[ApproachPool], tiers: list[int], k: int, repeats: int, seed: int
) -> list[SetPair]:
    """По ``repeats`` пар наборов на задачу и уровень (если решений хватает)."""
    rng = np.random.default_rng(seed)
    pairs = []
    for pool in pools:
        for tier in tiers:
            for _ in range(repeats):
                high = draw_set(pool, tier + 1, k, rng)
                low = draw_set(pool, tier, k, rng)
                if high is None or low is None:
                    break
                pairs.append(SetPair(pool.group, tier, high, low))
    return pairs


def _bootstrap_ci(
    values: np.ndarray, bootstrap: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% CI среднего по задачам (бутстреп задач)."""
    if bootstrap <= 0 or len(values) < 3:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(bootstrap, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


class Concordance:
    """Concordance мер разнообразия на наборах с известным числом подходов.

    Args:
        k: Размер набора (у авторов в основном тексте — 4).
        tiers: Уровни: ``n`` подходов против ``n + 1``.
        repeats: Пар наборов на задачу и уровень (B у авторов).
        bootstrap: Бутстреп-выборок задач для CI; 0 — без интервалов.
        seed: Сид выбора наборов и бутстрепа.
    """

    def __init__(
        self,
        k: int = 4,
        tiers: tuple[int, ...] | list[int] = (1, 2, 3),
        repeats: int = 50,
        bootstrap: int = 2000,
        seed: int = 0,
    ) -> None:
        """Задать протокол."""
        self.k = k
        self.tiers = list(tiers)
        self.repeats = repeats
        self.bootstrap = bootstrap
        self.seed = seed

    @staticmethod
    def active_metrics(
        metrics: list[ProblemMetric], records: list[ProblemSamples]
    ) -> list[ProblemMetric]:
        """Меры, для которых в прогоне есть артефакты; энкодеры — с кэшем, по одному на модель."""
        available = available_artifacts(records)
        active, cached = [], {}
        for metric in metrics:
            missing = metric.requirements() - available
            if missing:
                log.warning("Мера %s пропущена: нет %s", metric.name, ", ".join(sorted(missing)))
                continue
            encoder = getattr(metric, "encoder", None)
            if encoder is not None:
                key = (encoder.model_name, getattr(encoder, "prompt_name", None))
                setattr(metric, "encoder", cached.setdefault(key, CachedEncoder(encoder)))
            active.append(metric)
        return active

    def per_problem(self, metrics: list[ProblemMetric], pairs: list[SetPair]) -> pd.DataFrame:
        """Строка на (мера, задача, уровень): сколько пар угадано, ничьих, определено."""
        rows = []
        ordered = sorted(metrics, key=lambda m: (encoder_of(m) is not None, encoder_of(m) or ""))
        for i, metric in enumerate(ordered):
            stats: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
            for pair in pairs:
                problem = Problem(pair.group, "", "")
                high = metric(ProblemSamples(problem, pair.high))
                low = metric(ProblemSamples(problem, pair.low))
                s = stats[(pair.group, pair.tier)]
                s[0] += 1
                if np.isnan(high) or np.isnan(low):
                    continue
                s[1] += 1
                s[2] += high > low
                s[3] += high == low
            for (group, tier), (n_pairs, valid, wins, ties) in stats.items():
                rows.append(
                    {
                        "metric": metric.name,
                        "group": group,
                        "tier": tier,
                        "pairs": n_pairs,
                        "valid": valid,
                        "wins": wins,
                        "ties": ties,
                    }
                )
            encoder = encoder_of(metric)
            following = encoder_of(ordered[i + 1]) if i + 1 < len(ordered) else None
            if encoder is not None and encoder != following:
                release_models()
        return pd.DataFrame(rows)

    def summarize(self, table: pd.DataFrame) -> pd.DataFrame:
        """Сводка по мере и уровню.

        ``concordance`` — как у авторов: доля пар со строгим D(S_high) > D(S_low), ничья —
        промах; ``concordance_ties`` — ничья за половину (у мер с дискретными значениями,
        как Div-Equ, ничьих много, и строгий вариант для них ниже 0.5 даже у случайной
        меры). CI и ``above_random`` (нижняя граница CI > 0.5) — по ``concordance_ties``.
        """
        rng = np.random.default_rng(self.seed)
        rows = []
        for key, part in table.groupby(["metric", "tier"], sort=False):
            metric, tier = key  # ty: ignore[not-iterable]
            part = part[part["valid"] > 0]
            strict = (part["wins"] / part["valid"]).to_numpy(dtype=float)
            ties = ((part["wins"] + 0.5 * part["ties"]) / part["valid"]).to_numpy(dtype=float)
            lo, hi = _bootstrap_ci(ties, self.bootstrap, rng)
            rows.append(
                {
                    "metric": metric,
                    "tier": tier,
                    "problems": len(part),
                    "concordance": float(strict.mean()) if len(part) else float("nan"),
                    "concordance_ties": float(ties.mean()) if len(part) else float("nan"),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "above_random": bool(lo > 0.5),
                    "tie_rate": float(part["ties"].sum() / max(1, part["valid"].sum())),
                    "valid_rate": float(part["valid"].sum() / max(1, part["pairs"].sum())),
                }
            )
        return pd.DataFrame(rows)

    def run(
        self, metrics: list[ProblemMetric], records: list[ProblemSamples]
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Посчитать concordance мер по сэмплам одного прогона.

        Returns:
            Таблица по задачам, сводка по мерам и уровням, описание пулов.
        """
        active = self.active_metrics(metrics, records)
        pools = build_pools(records, active)
        pairs = draw_pairs(pools, self.tiers, self.k, self.repeats, self.seed)
        sizes = [len(s) for pool in pools for s in pool.solutions.values()]
        info = {
            "problems": len(pools),
            "approach_units": len(sizes),
            "mean_solutions_per_approach": float(np.mean(sizes)) if sizes else 0.0,
            "problems_per_tier": {
                tier: len({p.group for p in pairs if p.tier == tier}) for tier in self.tiers
            },
            "metrics": [m.name for m in active],
        }
        log.info("Пулы: %s", info)
        table = self.per_problem(active, pairs)
        summary = self.summarize(table) if len(table) else pd.DataFrame()
        return table, summary, info
