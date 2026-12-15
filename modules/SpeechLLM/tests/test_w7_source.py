import hashlib
import io
import json
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.source import SourceError, ensure_source

COMMIT = "a" * 40


@dataclass
class _Artifact:
    repo_id: str = "org/demo"
    commit: str = COMMIT

    @property
    def top_dir_name(self) -> str:
        return f"demo-{self.commit}"

    @property
    def archive_name(self) -> str:
        return f"demo-{self.commit[:8]}.tar.gz"

    @property
    def tarball_url(self) -> str:
        return f"https://example.invalid/{self.commit}.tar.gz"


def _make_tar(path: Path, entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    payload = buffer.getvalue()
    path.write_bytes(payload)
    return payload


def test_ensure_source_extracts_and_writes_lock(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    artifact = _Artifact()
    payload = _make_tar(
        tmp_path / "fixture.tar.gz",
        {
            f"{artifact.top_dir_name}/CMakeLists.txt": b"cmake_minimum_required(VERSION 3.14)\n",
            f"{artifact.top_dir_name}/tools/omni/omni.cpp": b"// omni\n",
        },
    )

    calls = []

    def fake_download(url, dest, **kwargs):
        calls.append((url, Path(dest)))
        Path(dest).write_bytes(payload)
        return None

    monkeypatch.setattr("w7lab.source.download_file", fake_download)
    outcome = ensure_source(artifact, src)

    assert outcome.repo_dir == src / "llama.cpp-omni"
    assert (outcome.repo_dir / "CMakeLists.txt").is_file()
    assert (outcome.repo_dir / "tools/omni/omni.cpp").is_file()
    lock = json.loads((src / "source.lock.json").read_text(encoding="utf-8"))
    assert lock["commit"] == COMMIT
    assert len(lock["archive_sha256"]) == 64

    again = ensure_source(artifact, src)
    assert again.repo_dir == outcome.repo_dir
    assert len(calls) == 1


def test_ensure_source_rejects_path_traversal(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    artifact = _Artifact()
    payload = _make_tar(
        tmp_path / "evil.tar.gz",
        {f"{artifact.top_dir_name}/ok.txt": b"ok", "../escape.txt": b"bad"},
    )

    monkeypatch.setattr(
        "w7lab.source.download_file",
        lambda url, dest, **kwargs: Path(dest).write_bytes(payload),
    )
    with pytest.raises(SourceError):
        ensure_source(artifact, src)
    assert not (tmp_path / "escape.txt").exists()


def test_ensure_source_uses_provided_archive(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    artifact = _Artifact()
    payload = _make_tar(
        tmp_path / "archive.tar.gz",
        {f"{artifact.top_dir_name}/CMakeLists.txt": b"cmake_minimum_required(VERSION 3.14)\n"},
    )

    def unexpected_download(*args, **kwargs):
        raise AssertionError("download_file should not be called")

    monkeypatch.setattr("w7lab.source.download_file", unexpected_download)
    outcome = ensure_source(artifact, src, archive_path=tmp_path / "archive.tar.gz")
    assert (outcome.repo_dir / "CMakeLists.txt").is_file()
    assert outcome.archive_sha256 == hashlib.sha256(payload).hexdigest()
