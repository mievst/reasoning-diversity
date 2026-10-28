"""Мелкие утилиты для воспроизводимости прогонов."""

import subprocess


def git_commit() -> str | None:
    """Хэш текущего коммита (с пометкой -dirty, если есть незакоммиченные правки)."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{commit}-dirty" if dirty else commit
