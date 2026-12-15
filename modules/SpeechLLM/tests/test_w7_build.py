import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.build import BuildConfig, BuildError, build, cmake_configure_args


def _config(tmp_path: Path) -> BuildConfig:
    return BuildConfig(
        source_dir=tmp_path / "src",
        build_dir=tmp_path / "build",
        cuda=True,
        cuda_architectures="75",
        jobs=8,
        source_commit="a" * 40,
    )


def test_cmake_configure_args_pin_cuda_arch_and_source(tmp_path):
    config = _config(tmp_path)
    args = cmake_configure_args(config)
    assert args[:2] == ["cmake", "-S"]
    assert str(config.source_dir) in args
    assert str(config.build_dir) in args
    assert "-DGGML_CUDA=ON" in args
    assert "-DCMAKE_CUDA_ARCHITECTURES=75" in args
    assert "-DCMAKE_BUILD_TYPE=Release" in args


def test_build_runs_configure_and_build_and_writes_log(tmp_path):
    config = _config(tmp_path)
    config.source_dir.mkdir(parents=True)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "--build" in cmd:
            bin_dir = config.build_dir / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "llama-omni-server").write_text("server")
            (bin_dir / "llama-omni-cli").write_text("cli")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    result = build(config, runner=fake_run)
    assert result.server_binary.is_file()
    assert result.cli_binary.is_file()
    assert len(calls) == 2
    assert calls[0][0][0] == "cmake"
    assert calls[1][0][0] == "cmake"
    assert "-j" in calls[1][0] and "8" in calls[1][0]
    assert result.log_path.is_file()
    assert "cmake" in result.log_path.read_text(encoding="utf-8")


def test_build_failure_reports_log_path(tmp_path):
    config = _config(tmp_path)
    config.source_dir.mkdir(parents=True)

    def failing_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    with pytest.raises(BuildError) as excinfo:
        build(config, runner=failing_run)
    assert excinfo.value.log_path.is_file()


def test_apply_source_patches_is_idempotent(tmp_path, monkeypatch):
    from w7lab.build import apply_source_patches

    source = tmp_path / "src"
    source.mkdir()
    (source / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    commit = "b" * 40
    patch_file = patch_dir / f"llama.cpp-omni-{commit[:8]}.patch"
    patch_file.write_text(
        "--- a/a.txt\n"
        "+++ b/a.txt\n"
        "@@ -1,3 +1,2 @@\n"
        " one\n"
        "-two\n"
        " three\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("w7lab.build.PATCH_DIR", patch_dir)

    assert apply_source_patches(source, commit) == [patch_file.name]
    assert (source / "a.txt").read_text(encoding="utf-8") == "one\nthree\n"
    assert apply_source_patches(source, commit) == [patch_file.name]
