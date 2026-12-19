"""Запуск эксперимента или выбранных этапов из корневого конфига."""

import logging
import shlex
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from reasoning_diversity.cli import CONFIG_DIR
from reasoning_diversity.cli.waves import run_step, sample_wave

log = logging.getLogger(__name__)


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    """Прочитать выбранный эксперимент и выполнить этапы в порядке конфига."""
    manifests = Path(CONFIG_DIR) / "experiment"
    options = {path.stem: path for path in manifests.glob("*.yaml")}
    if cfg.name not in options:
        raise ValueError(f"Выберите name из {', '.join(sorted(options))}")
    manifest = OmegaConf.load(options[cfg.name])
    cfg.workflow = manifest.workflow if "workflow" in manifest else cfg[manifest.pipeline]
    workflow = cfg.workflow
    if cfg.run_dir is not None:
        cfg.work_dir = cfg.run_dir
    selected = set(workflow if cfg.stages is None else cfg.stages)
    if not selected or selected - workflow.keys():
        raise ValueError(f"Для {cfg.name} доступны этапы {', '.join(workflow)}")

    for name, stage in workflow.items():
        if name not in selected:
            continue
        args = list(stage.args)
        if stage.command == "replay" and cfg.run_dir is None:
            if cfg.replay_mode != "manual":
                raise ValueError("Для E1 укажите run_dir с сохранёнными парами approaches")
            args = [arg for arg in args if not arg.startswith("run_dir=")]
        log.info("%s: %s %s", name, stage.command, shlex.join(args))
        if cfg.dry_run and stage.command not in {"replay", "e1_replay", "lean_extract"}:
            continue
        if stage.command == "sample_wave":
            failed = sample_wave(cfg.name, args, output_dir=Path(cfg.work_dir))
            if failed is None or failed:
                raise RuntimeError(f"Семплирование {cfg.name} не завершено. Ошибки: {failed}")
        elif not run_step(stage.command, *args):
            raise RuntimeError(f"Этап {name} завершился с ошибкой")


if __name__ == "__main__":
    main()
