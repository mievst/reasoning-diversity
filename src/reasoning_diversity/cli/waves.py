"""Прогнать волны моделей: семплирование, метрики и итоговая таблица одной командой.

Модели идут по очереди, каждая в своём процессе: скачалась, посчиталась, удалилась с диска.
Запуск заново продолжает с места остановки: готовые модели пропускаются. Одна упавшая модель
пропускается, две подряд — стоп: значит, сломано что-то общее.

Пример:
    uv run rd-waves                                # все три волны
    uv run rd-waves dapo_wave2                     # одна волна
    uv run rd-waves chunk_size=25                  # параметры с «=» уходят в rd-sample
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

from reasoning_diversity.cli.prefetch import experiment_models

WAVES = ["dapo_wave1", "dapo_wave2", "dapo_wave3"]
MAX_FAILS_IN_A_ROW = 2


def run_step(step: str, *args: str) -> bool:
    """Запустить шаг пайплайна (``sample``, ``evaluate``, ``correlate``) в своём процессе."""
    command = [sys.executable, "-m", f"reasoning_diversity.cli.{step}", *args]
    return subprocess.run(command, check=False).returncode == 0


def sample_wave(wave: str, extra: list[str], *, output_dir: Path | None = None) -> list[str] | None:
    """Посчитать модели волны.

    Returns:
        Упавшие модели; None, если волна остановлена из-за падений подряд.
    """
    failed = []
    in_a_row = 0
    wave_dir = output_dir if output_dir is not None else Path("experiments") / wave
    for model in experiment_models(wave):
        print(f"===== {wave}: {model}", flush=True)
        if run_step(
            "sample",
            f"experiment={wave}",
            f"model={model}",
            "hydra.mode=RUN",
            "weights.cleanup=true",
            f"hydra.run.dir={wave_dir.as_posix()}/{model}",
            *extra,
        ):
            in_a_row = 0
            continue
        print(f"!!!!! {model} УПАЛА, лог: {wave_dir / model / 'sample.log'}", flush=True)
        failed.append(model)
        in_a_row += 1
        if in_a_row >= MAX_FAILS_IN_A_ROW:
            return None
    return failed


def summary(wave_dir: Path) -> str:
    """Таблица для проверки глазами: по строке на модель."""
    table = pd.read_csv(wave_dir / "analysis" / "models.csv")
    columns = ["model", "accuracy", "answer_rate", "truncated_frac"]
    return table[columns].round(3).to_string(index=False)


def main() -> None:
    """Прогнать волны из аргументов (по умолчанию все)."""
    args = sys.argv[1:]
    extra = [a for a in args if "=" in a]
    waves = [a for a in args if "=" not in a] or WAVES
    all_failed = []
    for wave in waves:
        failed = sample_wave(wave, extra)
        if failed is None:
            sys.exit("!!!!! Две модели подряд упали, останавливаюсь. Починить и запустить заново.")
        all_failed += failed
        wave_dir = Path("experiments") / wave
        run_step("evaluate", f"run_dir={wave_dir}", "metrics=dapo", "~grader")
        if run_step("correlate", f"root={wave_dir}"):
            print(f"===== {wave}: итог\n{summary(wave_dir)}", flush=True)
        else:
            print(f"!!!!! {wave}: анализ не посчитался, сэмплы на месте", flush=True)
    if all_failed:
        sys.exit(
            f"!!!!! Упали: {', '.join(all_failed)}. Запустить заново — посчитаются только они."
        )


if __name__ == "__main__":
    main()
