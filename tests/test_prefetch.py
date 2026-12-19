from reasoning_diversity.cli.prefetch import _linux_wheel, collect, experiment_models
from reasoning_diversity.sampling.weights import (
    ALLOW_PATTERNS,
    IGNORE_PATTERNS,
    model_weights,
    patterns,
)


def test_collect_reads_sweeps_and_extras():
    items = collect(["dapo_wave1", "dapo_wave2", "dapo_wave3"], extras=True)
    repos = [(i.repo_id, i.repo_type) for i in items]
    assert len(repos) == len(set(repos))
    assert ("Qwen/Qwen3-14B-FP8", "model") in repos
    assert ("google/embeddinggemma-2", "model") in repos
    assert ("HuggingFaceH4/MATH-500", "dataset") in repos
    # одна и та же модель в двух карточках (qwen3.5_9b и qwen3.5_9b_think) качается один раз
    assert sum(r == "Qwen/Qwen3.5-9B" for r, _ in repos) == 1


def test_collect_without_extras_has_only_sweep_models():
    items = collect(["dapo_debug"], extras=False)
    assert {i.repo_id for i in items} == {"Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B"}
    waves = [experiment_models(f"dapo_wave{i}") for i in (1, 2, 3)]
    assert [len(w) for w in waves] == [14, 16, 5]
    assert len({m for w in waves for m in w}) == 35  # волны не пересекаются


def test_patterns_fall_back_to_bin_without_safetensors():
    assert patterns(["config.json", "model.safetensors"]) == (ALLOW_PATTERNS, IGNORE_PATTERNS)
    allow, ignore = patterns(["config.json", "pytorch_model.bin"])
    assert "*.bin" in allow
    assert "*.bin" not in ignore


def test_linux_wheel():
    assert _linux_wheel("numpy-2.3.0-cp312-cp312-manylinux_2_28_x86_64.whl")
    assert _linux_wheel("six-1.17.0-py2.py3-none-any.whl")
    assert _linux_wheel("vllm-0.32.0-cp38-abi3-manylinux_2_31_x86_64.whl")
    assert not _linux_wheel("numpy-2.3.0-cp312-cp312-win_amd64.whl")
    assert not _linux_wheel("numpy-2.3.0-cp313-cp313-manylinux_2_28_x86_64.whl")


def test_model_weights_keeps_local_path(tmp_path):
    with model_weights(str(tmp_path), cleanup=True) as path:
        assert path == str(tmp_path)
    assert tmp_path.exists()
