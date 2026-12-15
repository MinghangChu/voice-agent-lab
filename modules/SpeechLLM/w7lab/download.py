"""模型与源码文件的断点续传、sha256 校验和锁文件。"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from .manifest import ModelArtifact, ModelFile

_UA = "voice-agent-lab-w7/1.0"
_CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """下载失败，重试后仍不可用。"""


class ChecksumError(DownloadError):
    """文件内容与 manifest 固定的 sha256 不一致。"""


@dataclass(frozen=True)
class DownloadOutcome:
    path: Path
    size: int
    sha256: str
    downloaded: bool


Progress = Callable[[str, int, int | None], None]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_once(
    url: str,
    dest: Path,
    expected_size: int | None,
    timeout: float,
    chunk_size: int,
    progress: Progress | None,
    label: str,
) -> None:
    existing = dest.stat().st_size if dest.exists() else 0
    if expected_size is not None and existing > expected_size:
        dest.unlink()
        existing = 0
    if expected_size is not None and existing == expected_size:
        return

    headers = {"User-Agent": _UA}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and expected_size is not None and existing == expected_size:
            return
        raise

    status = getattr(response, "status", 200)
    mode = "ab" if status == 206 and existing else "wb"
    written = 0 if mode == "wb" else existing
    with open(dest, mode) as handle:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            if progress is not None:
                progress(label, written, expected_size)
    response.close()

    actual = dest.stat().st_size if dest.exists() else 0
    if expected_size is not None and actual != expected_size:
        raise DownloadError(
            f"{label}: expected {expected_size} bytes, got {actual} after download"
        )


def download_file(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    *,
    timeout: float = 60.0,
    retries: int = 5,
    retry_delay: float = 2.0,
    chunk_size: int = _CHUNK,
    progress: Progress | None = None,
    label: str | None = None,
) -> DownloadOutcome:
    """下载到 dest，支持 Range 续传；校验失败时删除文件并抛错。"""

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = label or dest.name

    if (
        expected_size is not None
        and dest.is_file()
        and dest.stat().st_size == expected_size
        and (expected_sha256 is None or sha256_file(dest) == expected_sha256)
    ):
        return DownloadOutcome(dest, expected_size, expected_sha256 or sha256_file(dest), False)

    for attempt in range(retries + 1):
        try:
            _download_once(
                url, dest, expected_size, timeout, chunk_size, progress, name
            )
            break
        except ChecksumError:
            raise
        except Exception as exc:  # noqa: BLE001 - 网络异常种类多，统一重试
            if attempt == retries:
                raise DownloadError(f"{name}: download failed: {exc}") from exc
            time.sleep(retry_delay * (2 ** attempt))

    if not dest.is_file():
        raise DownloadError(f"{name}: download produced no file")
    size = dest.stat().st_size
    if expected_size is not None and size != expected_size:
        raise DownloadError(f"{name}: expected {expected_size} bytes, got {size}")
    digest = sha256_file(dest)
    if expected_sha256 is not None and digest != expected_sha256:
        dest.unlink(missing_ok=True)
        raise ChecksumError(
            f"{name}: sha256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return DownloadOutcome(dest, size, digest, True)


def download_artifact(
    artifact: ModelArtifact,
    dest_dir: Path,
    source: str,
    *,
    lock_path: Path | None = None,
    progress: Progress | None = None,
) -> list[DownloadOutcome]:
    dest_dir = Path(dest_dir)
    outcomes: list[DownloadOutcome] = []
    for item in artifact.files:
        outcomes.append(
            download_file(
                artifact.resolve_url(source, item.path),
                dest_dir / item.path,
                item.size,
                item.sha256,
                progress=progress,
                label=item.path,
            )
        )
    if lock_path is not None:
        write_lock(
            artifact,
            source,
            [ModelFile(item.path, outcome.size, outcome.sha256)
             for item, outcome in zip(artifact.files, outcomes)],
            lock_path,
        )
    return outcomes


def write_lock(
    artifact: ModelArtifact,
    source: str,
    files: Iterable[ModelFile],
    path: Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "artifact": artifact.key,
        "repo_id": artifact.repo_id,
        "revision": artifact.revision,
        "source": source,
        "downloaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": [
            {"path": item.path, "size": item.size, "sha256": item.sha256}
            for item in sorted(files, key=lambda item: item.path)
        ],
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
