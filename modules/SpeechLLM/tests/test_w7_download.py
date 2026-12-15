import hashlib
import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.download import (
    ChecksumError,
    DownloadError,
    download_artifact,
    download_file,
    sha256_file,
    write_lock,
)

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB


class _RangeHandler(BaseHTTPRequestHandler):
    payload = PAYLOAD
    requests: list[dict] = []

    def do_GET(self):  # noqa: N802
        type(self).requests.append({"path": self.path, "range": self.headers.get("Range")})
        if self.path == "/missing":
            self.send_error(404)
            return
        start = 0
        range_header = self.headers.get("Range")
        if range_header:
            start = int(range_header.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.payload) - 1}/{len(self.payload)}")
        else:
            self.send_response(200)
        body = self.payload[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def http_server():
    _RangeHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", _RangeHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_download_file_full_then_skip(tmp_path, http_server):
    base, handler = http_server
    dest = tmp_path / "payload.bin"
    expected_sha = hashlib.sha256(PAYLOAD).hexdigest()

    first = download_file(f"{base}/payload", dest, len(PAYLOAD), expected_sha)
    assert first.downloaded is True
    assert first.size == len(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD

    second = download_file(f"{base}/payload", dest, len(PAYLOAD), expected_sha)
    assert second.downloaded is False
    assert len(handler.requests) == 1


def test_download_file_resumes_from_partial(tmp_path, http_server):
    base, handler = http_server
    dest = tmp_path / "payload.bin"
    dest.write_bytes(PAYLOAD[:12345])
    expected_sha = hashlib.sha256(PAYLOAD).hexdigest()

    outcome = download_file(f"{base}/payload", dest, len(PAYLOAD), expected_sha)

    assert outcome.downloaded is True
    assert dest.read_bytes() == PAYLOAD
    assert handler.requests[-1]["range"] == "bytes=12345-"


def test_download_file_rejects_bad_checksum(tmp_path, http_server):
    base, _ = http_server
    dest = tmp_path / "payload.bin"
    with pytest.raises(ChecksumError):
        download_file(f"{base}/payload", dest, len(PAYLOAD), "0" * 64)
    assert not dest.exists()


def test_download_file_retries_then_reports_missing(tmp_path, http_server):
    base, _ = http_server
    with pytest.raises(DownloadError):
        download_file(f"{base}/missing", tmp_path / "x.bin", retries=1, retry_delay=0)


@dataclass
class _FakeArtifact:
    key: str = "fake"
    repo_id: str = "org/fake"
    revision: str = "a" * 40
    files: tuple = ()

    def resolve_url(self, source: str, path: str) -> str:
        return self._url + path

    def total_size(self) -> int:
        return sum(item.size for item in self.files)

    def file(self, path: str):
        return next(item for item in self.files if item.path == path)


def test_download_artifact_skips_valid_and_writes_lock(tmp_path, http_server, monkeypatch):
    base, _ = http_server
    from w7lab.manifest import ModelFile

    payload_sha = hashlib.sha256(PAYLOAD).hexdigest()
    artifact = _FakeArtifact(files=(ModelFile("a.bin", len(PAYLOAD), payload_sha),))
    artifact._url = base + "/"
    lock_path = tmp_path / "models.lock.json"
    dest = tmp_path / "models"

    results = download_artifact(artifact, dest, source="modelscope", lock_path=lock_path)
    assert [item.path.name for item in results] == ["a.bin"]
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["files"][0]["sha256"] == payload_sha
    assert lock["revision"] == artifact.revision

    download_artifact(artifact, dest, source="modelscope", lock_path=lock_path)
    assert sha256_file(dest / "a.bin") == payload_sha


def test_write_lock_is_atomic_and_sorted(tmp_path):
    from w7lab.manifest import ModelFile

    lock_path = tmp_path / "nested" / "models.lock.json"
    sha = "b" * 64
    write_lock(
        artifact=_FakeArtifact(files=(ModelFile("z.bin", 1, sha), ModelFile("a.bin", 2, sha))),
        source="hf-mirror",
        files=[ModelFile("z.bin", 1, sha), ModelFile("a.bin", 2, sha)],
        path=lock_path,
    )
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    assert [item["path"] for item in data["files"]] == ["a.bin", "z.bin"]
    assert data["source"] == "hf-mirror"
    assert not (lock_path.parent / (lock_path.name + ".tmp")).exists()
