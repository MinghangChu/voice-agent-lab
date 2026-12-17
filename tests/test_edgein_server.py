"""EdgeIn 子进程管理：命令、环境、就绪检查与失败日志，不启动真实模型。"""

from pathlib import Path

import pytest

from rawpipe.services import process_server
from rawpipe.services.edgein_server import EdgeInServer, EdgeInServerConfig
from rawpipe.services.omni_server import ServerError


def make_config(tmp_path: Path) -> EdgeInServerConfig:
    python = tmp_path / "python"
    launcher = tmp_path / "edgein_launcher.py"
    source = tmp_path / "src"
    deps = tmp_path / "deps"
    bundle = tmp_path / "bundle"
    cuda = tmp_path / "cuda"
    kernels = tmp_path / "kernels"
    for path in (python, launcher):
        path.write_text("")
    for path in (source, deps, bundle, cuda):
        path.mkdir()
    return EdgeInServerConfig(
        python=python, launcher=launcher, source_dir=source, deps_dir=deps,
        bundle_dir=bundle, cuda_home=cuda, kernel_dir=kernels,
        host="127.0.0.1", port=18612, threads=3, startup_timeout=12.0,
    )


def test_config_builds_command_environment_and_ready_url(tmp_path):
    config = make_config(tmp_path)
    assert config.command() == [
        str(tmp_path / "python"), "-u", str(tmp_path / "edgein_launcher.py"),
        "--bundle", str(tmp_path / "bundle"),
        "--host", "127.0.0.1", "--port", "18612", "--threads", "3",
    ]
    env = config.environment({"PATH": "/usr/bin", "PYTHONPATH": "/old/path", "CUDA_HOME": "/wrong"})
    assert env["PYTHONPATH"] == f"{tmp_path / 'deps'}:{tmp_path / 'src'}:/old/path"
    assert env["PATH"] == f"{tmp_path / 'deps' / 'bin'}:{tmp_path / 'cuda' / 'bin'}:/usr/bin"
    assert env["CUDA_HOME"] == str(tmp_path / "cuda")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["EDGEINSTANT_KERNEL_DIR"] == str(tmp_path / "kernels")
    assert config.base_url == "http://127.0.0.1:18612"
    assert config.health_url == "http://127.0.0.1:18612/readyz"


class FakeProcess:
    def __init__(self, command, **kwargs):
        self.command = command
        self.kwargs = kwargs
        self.pid = 4321
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.stdout = iter(["starting\n", "loaded\n"])

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return self.returncode


class ExitingProcess(FakeProcess):
    def __init__(self, command, **kwargs):
        super().__init__(command, **kwargs)
        self.returncode = 1
        self.stdout = iter(["loading weights\n", "cuda boom\n"])


def test_start_checks_readyz_and_stops_process(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    processes = []
    health = []

    def popen(command, **kwargs):
        process = FakeProcess(command, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(process_server.subprocess, "Popen", popen)
    monkeypatch.setattr(process_server, "wait_for_health", lambda url, timeout, process=None: health.append((url, timeout)))
    server = EdgeInServer(config, log_path=tmp_path / "server.log")
    server.start()
    assert health == [(config.health_url, 12.0)]
    assert server.is_running and server.pid == 4321
    assert processes[0].command[0] == str(tmp_path / "python")
    assert processes[0].kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert processes[0].kwargs["cwd"] == str(tmp_path / "src")
    server.stop()
    assert processes[0].terminated
    assert not server.is_running


def test_start_failure_includes_log_tail_and_stops_process(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    processes = []

    def popen(command, **kwargs):
        process = ExitingProcess(command, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(process_server.subprocess, "Popen", popen)
    server = EdgeInServer(config, log_path=tmp_path / "server.log")
    with pytest.raises(ServerError, match="exited before health check") as exc:
        server.start()
    text = str(exc.value)
    assert "--- server log tail ---" in text
    assert "cuda boom" in text
    assert processes[0].terminated or processes[0].returncode == 1
    assert not server.is_running
