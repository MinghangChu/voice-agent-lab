"""W7 全双工探测的输入构造与事件分类。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .audio import SAMPLE_RATE_16K, split_wav_16k, write_audio


@dataclass(frozen=True)
class DuplexChunk:
    audio: Path
    image: Path | None = None


@dataclass(frozen=True)
class DuplexChunkResult:
    index: int
    speak: bool
    listen: bool
    text: str
    decode_sec: float


def chunks_from_audio(
    audio: Path, work_dir: Path, *, silence_chunks: int = 8
) -> list[DuplexChunk]:
    """把一段用户语音切成 1s 片段，后面补静音片段，模拟用户说完后的持续流。"""

    work_dir = Path(work_dir).resolve()
    chunks = [
        DuplexChunk(path)
        for path in split_wav_16k(Path(audio), work_dir, prefix="user")
    ]
    if silence_chunks > 0:
        silence = work_dir / "silence.wav"
        write_audio(
            silence,
            np.zeros(SAMPLE_RATE_16K, dtype=np.int16),
            SAMPLE_RATE_16K,
        )
        chunks.extend(DuplexChunk(silence) for _ in range(silence_chunks))
    return chunks


def chunks_from_case(prefix: str, limit: int) -> list[DuplexChunk]:
    """按 <prefix>XXXX.wav / .jpg 读取成对的音频与可选图像。"""

    if limit <= 0:
        raise ValueError("limit must be positive")
    base = Path(prefix).resolve()
    parent = base.parent
    stem = base.name
    chunks: list[DuplexChunk] = []
    for index in range(limit):
        audio = parent / f"{stem}{index:04d}.wav"
        if not audio.is_file():
            break
        image = parent / f"{stem}{index:04d}.jpg"
        chunks.append(DuplexChunk(audio, image if image.is_file() else None))
    if not chunks:
        raise FileNotFoundError(f"no chunks found for prefix {prefix}")
    return chunks


def classify_events(events: Iterable) -> tuple[bool, bool, str]:
    """从 SSE 事件判断本轮是 speak 还是 listen，并拼出文本。"""

    events = list(events)
    listen = any(bool(getattr(event, "is_listen", False)) for event in events)
    speak = any(
        (not getattr(event, "is_listen", False))
        and (bool(getattr(event, "content", "")) or bool(getattr(event, "stop", False)))
        for event in events
    )
    text = "".join(getattr(event, "content", "") for event in events).strip()
    return speak, listen, text
