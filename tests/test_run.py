"""Выбор этапов через единый конфиг эксперимента."""

from hydra import compose, initialize_config_dir

from reasoning_diversity.cli import CONFIG_DIR, run


def test_run_approaches_selected_stages_use_saved_run(monkeypatch) -> None:
    """Выбранные этапы сохраняют порядок протокола и читают существующие сэмплы."""
    launched = []

    def launch(command, *args):
        launched.append((command, args))
        return True

    monkeypatch.setattr(run, "run_step", launch)
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            "config",
            overrides=[
                "name=approaches",
                "run_dir=experiments/previous",
                "out_dir=experiments/review",
                "stages=[concordance,annotate]",
                "dry_run=false",
            ],
        )
    run.main.__wrapped__(cfg)
    assert launched == [
        ("steps", ("run_dir=experiments/previous", "annotate=all")),
        ("approaches", ("run_dir=experiments/previous",)),
    ]


def test_run_e1_manual_needs_no_samples(monkeypatch) -> None:
    """Ручной контроль запускается через E1 без пути к парам."""
    launched = []

    def launch(command, *args):
        launched.append((command, args))
        return True

    monkeypatch.setattr(run, "run_step", launch)
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            "config",
            overrides=["name=e1", "out_dir=experiments/test_e1", "replay_mode=manual"],
        )
    run.main.__wrapped__(cfg)
    assert launched == [
        (
            "replay",
            (
                "--config-name=stage/replay_diagnostics",
                "mode=manual",
                "hydra.run.dir=experiments/test_e1",
                "dry_run=True",
            ),
        ),
    ]
