"""llama-omni-server 子进程、健康检查与日志采集（W7 与 rawpipe 路线 2 共用）。"""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO


class ServerError(RuntimeError):
    """服务启动失败、健康检查超时或进程提前退出。"""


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


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_health(
    url: str,
    timeout: float,
    *,
    interval: float = 0.2,
    process: subprocess.Popen | None = None,
) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise ServerError(f"server exited before health check (code {process.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
        time.sleep(interval)
    raise ServerError(f"health check timed out after {timeout:.0f}s: {last_error}")


@dataclass
class OmniServer:
    config: OmniServerConfig
    log_path: Path
    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)
    _log: TextIO | None = field(default=None, init=False, repr=False)
    _reader: threading.Thread | None = field(default=None, init=False, repr=False)
    _lines: deque[str] = field(default_factory=lambda: deque(maxlen=4000), init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.config.host in ("0.0.0.0", "::") else self.config.host
        return f"http://{host}:{self.config.port}"

    @property
    def health_url(self) -> str:
        return self.base_url + "/health"

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def tail(self, count: int = 20) -> list[str]:
        with self._lock:
            return list(self._lines)[-count:]

    def _pump(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        assert self._log is not None
        for line in self._process.stdout:
            stripped = line.rstrip("\n")
            with self._lock:
                self._lines.append(stripped)
            self._log.write(line)
            self._log.flush()

    def start(self) -> None:
        if self.is_running:
            return
        self.log_path = Path(self.log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = self.config.command()
        if self.config.line_buffered and shutil.which("stdbuf"):
            command = ["stdbuf", "-oL", "-eL", *command]
        cwd = self.config.cwd or self.config.binary.parent
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._process = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        try:
            wait_for_health(
                self.health_url,
                self.config.startup_timeout,
                process=self._process,
            )
        except ServerError as exc:
            tail = "\n".join(self.tail(30))
            self.stop()
            raise ServerError(f"{exc}\n--- server log tail ---\n{tail}") from exc

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if self._reader is not None:
            self._reader.join(timeout=5)
            self._reader = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> "OmniServer":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
