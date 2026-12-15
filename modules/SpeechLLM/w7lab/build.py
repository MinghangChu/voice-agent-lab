"""llama.cpp-omni 的 CMake 配置、编译与构建记录。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

Runner = Callable[..., subprocess.CompletedProcess]
PATCH_DIR = Path(__file__).resolve().parent / "patches"


class BuildError(RuntimeError):
    def __init__(self, message: str, log_path: Path):
        super().__init__(message)
        self.log_path = Path(log_path)


@dataclass(frozen=True)
class BuildConfig:
    source_dir: Path
    build_dir: Path
    cuda: bool = True
    cuda_architectures: str = "75"
    jobs: int | None = None
    source_commit: str = ""

    def resolved_jobs(self) -> int:
        return self.jobs or os.cpu_count() or 1


@dataclass(frozen=True)
class BuildResult:
    server_binary: Path
    cli_binary: Path
    log_path: Path
    config: BuildConfig


def _patch_paths(commit: str) -> list[Path]:
    return sorted(PATCH_DIR.glob(f"llama.cpp-omni-{commit[:8]}*.patch"))


def apply_source_patches(source_dir: Path, commit: str) -> list[str]:
    """应用固定 commit 对应的最小源码补丁；返回该 commit 生效的全部补丁名。"""

    patch_paths = _patch_paths(commit)
    for patch_path in patch_paths:
        try:
            reverse = subprocess.run(
                ["patch", "-p1", "--dry-run", "-R", "-d", str(source_dir), "-i", str(patch_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if reverse.returncode == 0:
                continue
            result = subprocess.run(
                ["patch", "-p1", "-N", "-d", str(source_dir), "-i", str(patch_path)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as exc:
            raise BuildError(f"cannot run patch: {exc}", patch_path) from exc
        if result.returncode != 0:
            detail = (result.stdout + result.stderr).strip()
            raise BuildError(f"source patch failed: {detail}", patch_path)
    return [patch_path.name for patch_path in patch_paths]


def cmake_configure_args(config: BuildConfig) -> list[str]:
    args = [
        "cmake",
        "-S",
        str(config.source_dir),
        "-B",
        str(config.build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if config.cuda:
        args.append("-DGGML_CUDA=ON")
        args.append(f"-DCMAKE_CUDA_ARCHITECTURES={config.cuda_architectures}")
    return args


def cmake_build_args(config: BuildConfig) -> list[str]:
    return [
        "cmake",
        "--build",
        str(config.build_dir),
        "--config",
        "Release",
        "--target",
        "llama-omni-server",
        "llama-omni-cli",
        "-j",
        str(config.resolved_jobs()),
    ]


def _toolchain_info() -> dict[str, str]:
    info: dict[str, str] = {}
    for name, command in (
        ("cmake", ["cmake", "--version"]),
        ("nvcc", ["nvcc", "--version"]),
        ("g++", ["g++", "--version"]),
    ):
        executable = shutil.which(command[0])
        if executable is None:
            info[name] = "missing"
            continue
        try:
            output = subprocess.run(
                command, capture_output=True, text=True, check=False, timeout=20
            )
            info[name] = (output.stdout or output.stderr).splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            info[name] = "unavailable"
    return info


def build(
    config: BuildConfig,
    *,
    runner: Runner = subprocess.run,
    log_path: Path | None = None,
) -> BuildResult:
    log_path = Path(log_path) if log_path else config.build_dir / "build.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    applied_patches = apply_source_patches(config.source_dir, config.source_commit)
    commands = [cmake_configure_args(config), cmake_build_args(config)]

    with open(log_path, "w", encoding="utf-8") as log:
        if applied_patches:
            log.write("patches: " + ", ".join(applied_patches) + "\n")
        for command in commands:
            log.write("$ " + " ".join(command) + "\n")
            log.flush()
            try:
                runner(
                    command,
                    cwd=str(config.source_dir),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                raise BuildError(f"build command failed: {exc}", log_path) from exc

    server_binary = config.build_dir / "bin" / "llama-omni-server"
    cli_binary = config.build_dir / "bin" / "llama-omni-cli"
    missing = [str(path) for path in (server_binary, cli_binary) if not path.is_file()]
    if missing:
        raise BuildError(f"build finished but binary is missing: {', '.join(missing)}", log_path)

    lock_path = config.build_dir / "build.lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source_dir": str(config.source_dir),
                "source_commit": config.source_commit,
                "build_dir": str(config.build_dir),
                "cuda": config.cuda,
                "cuda_architectures": config.cuda_architectures,
                "jobs": config.resolved_jobs(),
                "configure": cmake_configure_args(config),
                "build": cmake_build_args(config),
                "patches": applied_patches,
                "toolchain": _toolchain_info(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return BuildResult(server_binary, cli_binary, log_path, config)
