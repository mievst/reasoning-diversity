from pathlib import Path

# Абсолютный путь: относительный config_path Hydra через entry point (uv run rd-*)
# пытается разрешить как python-модуль и не находит
CONFIG_DIR = str(Path(__file__).resolve().parents[3] / "configs")
