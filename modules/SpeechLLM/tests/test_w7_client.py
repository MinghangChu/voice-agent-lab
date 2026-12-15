import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rawpipe.services.omni_client import ClientError, DecodeEvent, OmniClient


class _Handler(BaseHTTPRequestHandler):
    init_payloads: list[dict] = []
    prefill_payloads: list[dict] = []
    decode_payloads: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/stream/omni_init":
            type(self).init_payloads.append(payload)
            self._json({"success": True})
        elif self.path == "/v1/stream/prefill":
            type(self).prefill_payloads.append(payload)
            self._json({"success": True, "cnt": payload["cnt"]})
        elif self.path == "/v1/stream/decode":
            type(self).decode_payloads.append(payload)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in (
                {"content": "你", "stop": False, "is_listen": False},
                {"content": "好", "stop": False, "is_listen": False},
                {"content": "", "stop": True, "is_listen": False},
            ):
                self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        elif self.path == "/error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"boom"}}')
        else:
            self.send_error(404)

    def _json(self, payload):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def base_url():
    _Handler.init_payloads = []
    _Handler.prefill_payloads = []
    _Handler.decode_payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_init_and_prefill_payloads(base_url, tmp_path):
    client = OmniClient(base_url)
    client.omni_init(
        media_type=1,
        duplex_mode=False,
        output_dir=tmp_path / "out",
        voice_audio=None,
        tts_gpu_layers=100,
        token2wav_device="gpu:0",
    )
    client.prefill(tmp_path / "chunk.wav", cnt=1)

    assert _Handler.init_payloads[0]["media_type"] == 1
    assert _Handler.init_payloads[0]["duplex_mode"] is False
    assert _Handler.init_payloads[0]["output_dir"] == str(tmp_path / "out")
    assert _Handler.prefill_payloads[0] == {
        "audio_path_prefix": str(tmp_path / "chunk.wav"),
        "cnt": 1,
    }


def test_decode_streams_events(base_url):
    client = OmniClient(base_url)
    events = list(client.decode(round_idx=2))
    assert [event.content for event in events] == ["你", "好", ""]
    assert events[-1].stop is True
    assert all(isinstance(event, DecodeEvent) for event in events)
    assert _Handler.decode_payloads[0] == {"debug_dir": "", "round_idx": 2}


def test_http_error_includes_body(base_url):
    client = OmniClient(base_url)
    with pytest.raises(ClientError) as excinfo:
        client._post_json("/error", {}, 5.0)  # noqa: SLF001
    assert "boom" in str(excinfo.value)
