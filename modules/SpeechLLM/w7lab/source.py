"""llama.cpp-omni 源码包的获取、安全解包与版本锁。"""

from __future__ import annotations

import json
import shutil
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .download import download_file, sha256_file
from .manifest import SourceArtifact


class SourceError(RuntimeError):
    """源码包不可用或内容不安全。"""


@dataclass(frozen=True)
class SourceOutcome:
    repo_dir: Path
    archive: Path
    commit: str
    archive_sha256: str


def _lock_matches(path: Path, commit: str) -> bool:
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("commit") == commit
    except (OSError, ValueError):
        return False


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = []
        for member in tar.getmembers():
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise SourceError(f"{archive}: unsafe path in archive: {member.name}")
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise SourceError(f"{archive}: unsupported entry type: {member.name}")
            target = (dest / member.name).resolve()
            if target != dest and dest not in target.parents:
                raise SourceError(f"{archive}: entry escapes destination: {member.name}")
            members.append(member)
        tar.extractall(dest, members=members)


def ensure_source(
    artifact: SourceArtifact,
    source_dir: Path,
    *,
    archive_path: Path | None = None,
    retries: int = 30,
    retry_delay: float = 3.0,
) -> SourceOutcome:
    """确保 source_dir/llama.cpp-omni 是固定 commit 的源码。

    archive_path 用于复用已下载的源码包；调用方负责确认它对应固定 commit。
    """

    source_dir = Path(source_dir)
    repo_dir = source_dir / "llama.cpp-omni"
    lock_path = source_dir / "source.lock.json"

    if _lock_matches(lock_path, artifact.commit) and (repo_dir / "CMakeLists.txt").is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        archive = source_dir / lock.get("archive", artifact.archive_name)
        return SourceOutcome(repo_dir, archive, artifact.commit, lock["archive_sha256"])

    source_dir.mkdir(parents=True, exist_ok=True)
    if archive_path is not None:
        archive = Path(archive_path)
        if not archive.is_file():
            raise SourceError(f"source archive not found: {archive}")
    else:
        archive = source_dir / artifact.archive_name
        download_file(
            artifact.tarball_url,
            archive,
            retries=retries,
            retry_delay=retry_delay,
            timeout=60.0,
            label=artifact.archive_name,
        )
    archive_sha256 = sha256_file(archive)

    extract_dir = source_dir / f".extract-{artifact.commit[:8]}"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    try:
        _safe_extract(archive, extract_dir)
        top = extract_dir / artifact.top_dir_name
        if not top.is_dir():
            raise SourceError(f"{archive}: missing top-level directory {artifact.top_dir_name}")
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        shutil.move(str(top), str(repo_dir))
    finally:
        shutil.rmtree(extract_dir, ignore_errors=True)

    lock_path.write_text(
        json.dumps(
            {
                "repo_id": artifact.repo_id,
                "commit": artifact.commit,
                "archive": archive.name,
                "archive_sha256": archive_sha256,
                "archive_size": archive.stat().st_size,
                "extracted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return SourceOutcome(repo_dir, archive, artifact.commit, archive_sha256)
