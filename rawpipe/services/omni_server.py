"""llama-omni-server 子进程、健康检查与日志采集（W7 与 rawpipe 路线 2 共用）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .process_server import ProcessServer, ServerError, free_port, wait_for_health

__all__ = ["OmniServer", "OmniServerConfig", "ServerError", "free_port", "wait_for_health"]


@dataclass(frozen=True)
class OmniServerConfig:
    binary: Path
    model_path: Path
    host: str = "127.0.0.1"
    port: int = 9060
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    extra_args: tuple[str, ...] = ()
    cwd: Path | None = None
    startup_timeout: float = 180.0
    line_buffered: bool = True

    def command(self) -> list[str]:
        return [
            str(self.binary),
            "--model",
            str(self.model_path),
            "-ngl",
            str(self.n_gpu_layers),
            "--ctx-size",
            str(self.ctx_size),
            "--host",
            self.host,
            "--port",
            str(self.port),
            *self.extra_args,
        ]


@dataclass
class OmniServer:
    config: OmniServerConfig
    log_path: Path
    _process: ProcessServer = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._process = ProcessServer(
            command=self.config.command(),
            health_url=self.health_url,
            log_path=self.log_path,
            cwd=self.config.cwd or self.config.binary.parent,
            startup_timeout=self.config.startup_timeout,
            line_buffered=self.config.line_buffered,
        )

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "::") else self.config.host
        return f"http://{host}:{self.config.port}"

    @property
    def health_url(self) -> str:
        return self.base_url + "/health"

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

    def __enter__(self) -> "OmniServer":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
