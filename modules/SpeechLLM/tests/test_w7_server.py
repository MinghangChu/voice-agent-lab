import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rawpipe.services.omni_server import (
    OmniServer,
    OmniServerConfig,
    ServerError,
    free_port,
    wait_for_health,
)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


def test_wait_for_health_polls_until_ready():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        wait_for_health(f"http://127.0.0.1:{server.server_port}/health", timeout=2)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_wait_for_health_times_out():
    with pytest.raises(ServerError):
        wait_for_health("http://127.0.0.1:1/health", timeout=0.3, interval=0.05)


def test_server_config_command_includes_model_and_port(tmp_path):
    config = OmniServerConfig(
        binary=tmp_path / "llama-omni-server",
        model_path=tmp_path / "models" / "MiniCPM-o-4_5-Q4_K_M.gguf",
        port=9123,
        n_gpu_layers=42,
        ctx_size=2048,
        extra_args=("--temp", "0.7"),
    )
    command = config.command()
    assert command[0] == str(config.binary)
    assert command[command.index("--model") + 1] == str(config.model_path)
    assert command[command.index("-ngl") + 1] == "42"
    assert command[command.index("--ctx-size") + 1] == "2048"
    assert command[command.index("--port") + 1] == "9123"
    assert command[-2:] == ["--temp", "0.7"]


def test_server_lifecycle_with_fake_binary(tmp_path):
    script = tmp_path / "fake_omni_server.py"
    script.write_text(
        """#!/usr/bin/env python3
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
args, _ = parser.parse_known_args()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args):
        pass

print("fake server ready", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    port = free_port()
    config = OmniServerConfig(
        binary=script,
        model_path=tmp_path / "model.gguf",
        port=port,
        line_buffered=False,
        startup_timeout=5,
    )
    log_path = tmp_path / "server.log"
    server = OmniServer(config, log_path=log_path)
    server.start()
    assert server.is_running
    assert "fake server ready" in log_path.read_text(encoding="utf-8")
    server.stop()
    assert not server.is_running
