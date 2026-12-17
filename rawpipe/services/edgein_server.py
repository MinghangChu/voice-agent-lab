"""EdgeIn-Omni-2B 子进程的生命周期、就绪检查与日志尾部采集。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .process_server import ProcessServer


@dataclass(frozen=True)
class EdgeInServerConfig:
    python: Path
    launcher: Path
    source_dir: Path
    deps_dir: Path
    bundle_dir: Path
    cuda_home: Path
    kernel_dir: Path
    host: str = "127.0.0.1"
    port: int = 18611
    threads: int = 4
    startup_timeout: float = 300.0

    def command(self) -> list[str]:
        return [
            str(self.python),
            "-u",
            str(self.launcher),
            "--bundle",
            str(self.bundle_dir),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--threads",
            str(self.threads),
        ]

    def environment(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ if base is None else base)
        pythonpath = [str(self.deps_dir), str(self.source_dir)]
        if env.get("PYTHONPATH"):
            pythonpath.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        env["CUDA_HOME"] = str(self.cuda_home)
        path_parts = [str(self.deps_dir / "bin"), str(self.cuda_home / "bin")]
        if env.get("PATH"):
            path_parts.append(env["PATH"])
        env["PATH"] = os.pathsep.join(path_parts)
        env["HF_HUB_OFFLINE"] = "1"
        env["EDGEINSTANT_KERNEL_DIR"] = str(self.kernel_dir)
        return env

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}"

    @property
    def health_url(self) -> str:
        return self.base_url + "/readyz"


@dataclass
class EdgeInServer:
    config: EdgeInServerConfig
    log_path: Path
    _process: ProcessServer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._process = ProcessServer(
            command=self.config.command(),
            health_url=self.config.health_url,
            log_path=self.log_path,
            cwd=self.config.source_dir,
            env=self.config.environment(),
            startup_timeout=self.config.startup_timeout,
            line_buffered=False,
        )

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def health_url(self) -> str:
        return self.config.health_url

    @property
    def is_running(self) -> bool:
        return self._process.is_running

    @property
    def pid(self) -> int | None:
        return self._process.pid

    def tail(self, count: int = 20) -> list[str]:
        return self._process.tail(count)

    def start(self) -> None:
        self._process.start()

    def stop(self) -> None:
        self._process.stop()

    def __enter__(self) -> "EdgeInServer":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
