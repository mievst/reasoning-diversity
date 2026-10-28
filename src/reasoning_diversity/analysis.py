"""Корреляции метрик разнообразия с метриками возможностей по набору прогонов.

Два уровня:

- **по моделям** — точка = прогон (модель), значения из results.json; как в
  Diversity-Aware PO (Div-Equ ↔ Potential@16 по 12 моделям, отдельно «сильные» с
  Pass@1 > 0.4). Точек мало, поэтому к каждому коэффициенту — бутстреп-интервал;
- **по задачам внутри модели** — точка = задача, значения из per_problem.parquet;
  Spearman для каждой модели отдельно.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

log = logging.getLogger(__name__)


def find_runs(root: str | Path) -> list[Path]:
    """Папки прогонов (с results.json) внутри ``root``, включая сам ``root``."""
    return sorted(p.parent for p in Path(root).rglob("results.json"))


def _residualize(v: np.ndarray, z: np.ndarray | None) -> np.ndarray:
    """Остаток v после линейной регрессии на контроли z (с константой)."""
    if z is None:
        return v
    design = np.column_stack([np.ones(len(v)), z])
    coef, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coef


def _corr(x: np.ndarray, y: np.ndarray, z: np.ndarray | None = None) -> tuple[float, float]:
    """Pearson и Spearman; с контролями z — частные (Spearman — на рангах)."""
    min_points = 3 + (0 if z is None else z.shape[1])
    if len(x) < min_points or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    xr, yr = _residualize(x, z), _residualize(y, z)
    rank = stats.rankdata
    zr = None if z is None else np.column_stack([rank(col) for col in z.T])
    xs, ys = _residualize(rank(x), zr), _residualize(rank(y), zr)
    if np.ptp(xr) < 1e-12 or np.ptp(yr) < 1e-12:
        return float("nan"), float("nan")
    return float(stats.pearsonr(xr, yr)[0]), float(stats.pearsonr(xs, ys)[0])


def correlate(
    x: np.ndarray,
    y: np.ndarray,
    bootstrap: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    controls: np.ndarray | None = None,
) -> dict[str, float]:
    """Pearson, Spearman, R² линейной регрессии и бутстреп-интервалы.

    Args:
        x: Значения предиктора по точкам.
        y: Значения цели по точкам.
        bootstrap: Число бутстреп-выборок (точки с возвращением); 0 — без интервалов.
        seed: Сид бутстрепа.
        level: Уровень интервалов.
        controls: Контрольные переменные [точки × c] — тогда коэффициенты частные: из x и
            y вычитается линейное влияние контролей (например, доли обрезанных ответов).

    Returns:
        ``n``, ``pearson``, ``spearman``, ``r2`` и ``*_lo`` / ``*_hi`` для коэффициентов.
    """
    z = None if controls is None else np.asarray(controls, dtype=float).reshape(len(x), -1)
    mask = ~(np.isnan(x) | np.isnan(y))
    if z is not None:
        mask &= ~np.isnan(z).any(axis=1)
        z = z[mask]
    x, y = x[mask], y[mask]
    pearson, spearman = _corr(x, y, z)
    result = {"n": len(x), "pearson": pearson, "spearman": spearman, "r2": pearson**2}
    if bootstrap and len(x) >= 3:
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(bootstrap):
            idx = rng.integers(0, len(x), len(x))
            samples.append(_corr(x[idx], y[idx], None if z is None else z[idx]))
        boot = np.array(samples)
        alpha = (1 - level) / 2
        for j, name in enumerate(("pearson", "spearman")):
            values = boot[:, j][~np.isnan(boot[:, j])]
            lo, hi = np.quantile(values, [alpha, 1 - alpha]) if len(values) else (np.nan, np.nan)
            result[f"{name}_lo"], result[f"{name}_hi"] = float(lo), float(hi)
    return result


class CorrelationAnalysis:
    """Корреляции предикторов ``x`` с целями ``y`` по моделям и по задачам.

    Args:
        x: Метрики-предикторы (имена из results.json → metrics), например ``div_equ@16``.
        y: Цели, например ``potential@16``.
        groups: Подмножества моделей: имя → None (все) или ``{column, min}`` — оставить
            модели с ``column >= min`` (в статье — «сильные», Pass@1 > 0.4).
        bootstrap: Число бутстреп-выборок.
        seed: Сид бутстрепа.
        per_problem: Считать ли корреляции по задачам внутри каждой модели.
        per_problem_y: Цели для уровня задач (по умолчанию — те же ``y``). Potential@k на
            уровне задачи вырождается в pass@k, поэтому там лучше gain@k.
        controls: Контрольные переменные для частных корреляций по моделям (например,
            ``truncated_frac``): для каждой пары (x, y) считаются и обычная, и частная.
        plots: Рисовать ли scatter-графики x против y.
    """

    def __init__(
        self,
        x: list[str],
        y: list[str],
        groups: dict[str, dict | None] | None = None,
        bootstrap: int = 2000,
        seed: int = 0,
        per_problem: bool = True,
        per_problem_y: list[str] | None = None,
        controls: list[str] | None = None,
        plots: bool = True,
    ) -> None:
        """Задать, что с чем коррелируем."""
        self.x = list(x)
        self.y = list(y)
        self.groups = dict(groups or {"all": None})
        self.bootstrap = bootstrap
        self.seed = seed
        self.per_problem = per_problem
        self.per_problem_y = list(per_problem_y) if per_problem_y else self.y
        self.controls = list(controls or [])
        self.plots = plots

    @staticmethod
    def collect(runs: list[Path]) -> pd.DataFrame:
        """Таблица «прогон × метрики» из results.json и meta.json."""
        rows = []
        for run in runs:
            summary = json.loads((run / "results.json").read_text(encoding="utf-8"))
            meta_path = run / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            row = {"run": str(run), "model": meta.get("model", run.name)}
            row.update({k: v for k, v in summary.items() if isinstance(v, int | float)})
            row.update(summary.get("metrics", {}))
            rows.append(row)
        table = pd.DataFrame(rows)
        # Метрика, не определённая для прогона, приходит как null → NaN
        numeric = [c for c in table.columns if c not in ("run", "model")]
        table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
        return table

    def _select(self, table: pd.DataFrame, group: dict | None) -> pd.DataFrame:
        if group is None:
            return table
        column = group["column"]
        if column not in table:
            log.warning("Нет колонки %s для фильтра — группа пустая", column)
            return table.iloc[0:0]
        return table[table[column] >= group["min"]]

    def by_model(self, table: pd.DataFrame) -> pd.DataFrame:
        """Корреляции по моделям для всех пар (x, y) и групп."""
        rows = []
        for group_name, group in self.groups.items():
            subset = self._select(table, group)
            for x in self.x:
                for y in self.y:
                    if x not in subset or y not in subset:
                        continue
                    xs, ys = subset[x].to_numpy(dtype=float), subset[y].to_numpy(dtype=float)
                    stats_row = correlate(xs, ys, self.bootstrap, self.seed)
                    rows.append({"group": group_name, "x": x, "y": y, "control": "", **stats_row})
                    for control in self.controls:
                        if control not in subset:
                            log.warning("Нет контрольной колонки %s", control)
                            continue
                        z = subset[control].to_numpy(dtype=float)
                        partial = correlate(xs, ys, self.bootstrap, self.seed, controls=z)
                        rows.append(
                            {"group": group_name, "x": x, "y": y, "control": control, **partial}
                        )
        return pd.DataFrame(rows)

    def by_problem(self, runs: list[Path], table: pd.DataFrame) -> pd.DataFrame:
        """Spearman по задачам внутри каждой модели."""
        rows = []
        for run, model in zip(runs, table["model"], strict=True):
            path = run / "per_problem.parquet"
            if not path.exists():
                continue
            problems = pd.read_parquet(path)
            for x in self.x:
                for y in self.per_problem_y:
                    if x not in problems or y not in problems:
                        continue
                    stats_row = correlate(
                        problems[x].to_numpy(dtype=float),
                        problems[y].to_numpy(dtype=float),
                        bootstrap=0,
                    )
                    rows.append({"model": model, "x": x, "y": y, **stats_row})
        return pd.DataFrame(rows)

    def plot(self, table: pd.DataFrame, out_dir: Path) -> None:
        """Scatter x против y с подписями моделей, по файлу на пару."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for x in self.x:
            for y in self.y:
                if x not in table or y not in table:
                    continue
                points = table.dropna(subset=[x, y])
                if points.empty:
                    continue
                fig, ax = plt.subplots(figsize=(6, 4.5))
                ax.scatter(points[x], points[y])
                for _, row in points.iterrows():
                    ax.annotate(str(row["model"]), (row[x], row[y]), fontsize=7, alpha=0.8)
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(out_dir / f"{x}__vs__{y}.png".replace("@", "_at_"), dpi=150)
                plt.close(fig)

    def run(self, root: str | Path, out_dir: str | Path) -> pd.DataFrame:
        """Собрать прогоны из ``root``, посчитать и сохранить всё в ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        runs = find_runs(root)
        if not runs:
            raise FileNotFoundError(f"в {root} нет прогонов с results.json")
        table = self.collect(runs)
        # lineterminator: на Windows pandas иначе пишет CRLF
        table.to_csv(out_dir / "models.csv", index=False, lineterminator="\n")
        result = self.by_model(table)
        result.to_csv(out_dir / "correlations.csv", index=False, lineterminator="\n")
        if self.per_problem:
            self.by_problem(runs, table).to_csv(
                out_dir / "per_problem_correlations.csv", index=False, lineterminator="\n"
            )
        if self.plots:
            self.plot(table, out_dir)
        return result
