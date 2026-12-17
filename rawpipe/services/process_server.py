"""受管子进程服务的公共部分：命令、日志采集、就绪检查和退出清理。

OmniServer（路线 2）和 EdgeInServer（路线 3/4）都用它启动本地模型服务。
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Mapping, TextIO


class ServerError(RuntimeError):
    """服务启动失败、健康检查超时或进程提前退出。"""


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


class ProcessServer:
    """起一个子进程，持续把 stdout/stderr 收进日志，等就绪 URL 返回 200。"""

    def __init__(
        self,
        *,
        command: list[str],
        health_url: str,
        log_path: str | Path,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        startup_timeout: float = 180.0,
        line_buffered: bool = True,
    ):
        self.command = list(command)
        self.health_url = health_url
        self.log_path = Path(log_path)
        self.cwd = Path(cwd) if cwd is not None else Path(self.command[0]).parent
        self.env = dict(env) if env is not None else None
        self.startup_timeout = startup_timeout
        self.line_buffered = line_buffered
        self._process: subprocess.Popen | None = None
        self._log: TextIO | None = None
        self._reader: threading.Thread | None = None
        self._lines: deque[str] = deque(maxlen=4000)
        self._lock = threading.Lock()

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
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = list(self.command)
        if self.line_buffered and shutil.which("stdbuf"):
            command = ["stdbuf", "-oL", "-eL", *command]
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._process = subprocess.Popen(
            command,
            cwd=str(self.cwd),
            env=self.env,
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
            wait_for_health(self.health_url, self.startup_timeout, process=self._process)
        except ServerError as exc:
            self.stop()
            tail = "\n".join(self.tail(30))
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
