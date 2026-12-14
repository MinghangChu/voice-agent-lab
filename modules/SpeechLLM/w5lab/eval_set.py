"""W5 评测集：FLEURS 中文、CANDOR 英文、Kokoro 24kHz 中文。

选择规则固定：每个分层按来源顺序等距取样，保证换机器、重跑得到同一批片段。
CANDOR 音频受原始许可限制，不写入仓库，只保留指标。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from rawpipe.audio.format import resample

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EVAL_ROOT = Path(os.environ.get(
    "W5_EVAL_ROOT", "/root/autodl-tmp/voice-agent-evals"))
DEFAULT_TTS_ROOT = Path(os.environ.get(
    "W5_TTS_ROOT", REPO_ROOT / "docs/tts-voices/v1_1_zh"))
KOKORO_TEXT = "你好，我是一个语音助手，很高兴认识你。"
STRATA = ("fleurs_zh_16k", "candor_en_16k", "kokoro_zh_24k")
EXPECTED_COUNTS = {"fleurs_zh_16k": 12, "candor_en_16k": 12, "kokoro_zh_24k": 8}


@dataclass(frozen=True)
class Clip:
    id: str
    stratum: str
    language: str
    path: Path
    text: str
    sample_rate: int
    duration_s: float
    source: str


def select_evenly(items: list, count: int) -> list:
    """从已排序的列表里等距取 count 个；count 大于列表长度时取全部。"""
    if count <= 0:
        raise ValueError(f"count 必须为正数，收到 {count}")
    if count >= len(items):
        return list(items)
    indices = np.linspace(0, len(items) - 1, count).astype(int)
    return [items[i] for i in indices]


def _fleurs_clips(root: Path, count: int) -> list[Clip]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    candidates = []
    for item in manifest:
        duration = float(item["seconds"])
        if 3.0 <= duration <= 15.0:
            candidates.append((root / item["file"], item["text"], duration, item["file"]))
    candidates.sort(key=lambda row: row[3])
    clips = []
    for path, text, duration, source in select_evenly(candidates, count):
        info = sf.info(path)
        clips.append(Clip(
            id=f"fleurs_{path.stem}", stratum="fleurs_zh_16k", language="zh",
            path=path, text=text, sample_rate=info.samplerate,
            duration_s=duration, source=f"fleurs/test/{path.name}"))
    return clips


def _candor_clips(root: Path, count: int) -> list[Clip]:
    candidates = []
    for directory in root.iterdir():
        if not directory.is_dir() or not directory.name.isdigit():
            continue
        wav = directory / "input.wav"
        transcript = directory / "transcription.json"
        if not wav.is_file() or not transcript.is_file():
            continue
        info = sf.info(wav)
        words = json.loads(transcript.read_text(encoding="utf-8"))
        text = " ".join(item["text"] for item in words).strip()
        if 2.5 <= info.duration <= 10.0 and len(text.split()) >= 4:
            candidates.append((int(directory.name), wav, text, info))
    candidates.sort(key=lambda row: row[0])
    clips = []
    for number, path, text, info in select_evenly(candidates, count):
        clips.append(Clip(
            id=f"candor_{number}", stratum="candor_en_16k", language="en",
            path=path, text=text, sample_rate=info.samplerate,
            duration_s=info.duration, source=f"candor/pause_handling/{number}/input.wav"))
    return clips


def _kokoro_clips(root: Path, count: int) -> list[Clip]:
    female = sorted(root.glob("voice_zf_*.wav"))
    male = sorted(root.glob("voice_zm_*.wav"))
    per_gender = count // 2
    selected = select_evenly(female, per_gender) + select_evenly(male, count - per_gender)
    clips = []
    for path in selected:
        info = sf.info(path)
        voice = path.stem.removeprefix("voice_")
        clips.append(Clip(
            id=f"kokoro_{voice}", stratum="kokoro_zh_24k", language="zh",
            path=path, text=KOKORO_TEXT, sample_rate=info.samplerate,
            duration_s=info.duration, source=f"kokoro/{path.name}"))
    return clips


def validate_clips(clips: list[Clip], expected_counts: dict[str, int] | None = None) -> None:
    expected_counts = expected_counts or EXPECTED_COUNTS
    expected_counts = {stratum: expected_counts.get(stratum, 0) for stratum in STRATA}
    if len({clip.id for clip in clips}) != len(clips):
        raise ValueError("评测集里有重复的 clip id")
    counts = {stratum: 0 for stratum in STRATA}
    for clip in clips:
        if clip.stratum not in counts:
            raise ValueError(f"未知分层 {clip.stratum}")
        if not clip.text.strip():
            raise ValueError(f"{clip.id} 没有参考文本")
        if not clip.path.is_file():
            raise FileNotFoundError(clip.path)
        if clip.duration_s <= 0 or clip.sample_rate not in (16000, 24000):
            raise ValueError(f"{clip.id} 的时长/采样率异常")
        counts[clip.stratum] += 1
    if counts != expected_counts:
        raise ValueError(f"分层条数不对：期望 {expected_counts}，实际 {counts}")


def build_eval_set(eval_root: str | Path | None = None,
                   tts_root: str | Path | None = None) -> list[Clip]:
    eval_root = Path(eval_root or DEFAULT_EVAL_ROOT)
    tts_root = Path(tts_root or DEFAULT_TTS_ROOT)
    fleurs = eval_root / "data/modules/asr/fleurs_cmn_hans_cn"
    candor = eval_root / "data/e2e/full_duplex_bench/v1_0/candor_pause_handling"
    for path in (fleurs, candor, tts_root):
        if not path.exists():
            raise FileNotFoundError(f"评测数据不存在：{path}")
    clips = (_fleurs_clips(fleurs, EXPECTED_COUNTS["fleurs_zh_16k"])
             + _candor_clips(candor, EXPECTED_COUNTS["candor_en_16k"])
             + _kokoro_clips(tts_root, EXPECTED_COUNTS["kokoro_zh_24k"]))
    validate_clips(clips)
    return clips


def manifest_rows(clips: list[Clip]) -> list[dict]:
    return [{
        "id": clip.id,
        "stratum": clip.stratum,
        "language": clip.language,
        "duration_s": f"{clip.duration_s:.2f}",
        "sample_rate": clip.sample_rate,
        # CANDOR 的转写受原始许可限制，只保留哈希，不把文本写进仓库
        "text": clip.text if clip.stratum != "candor_en_16k" else "",
        "text_sha256": hashlib.sha256(clip.text.encode("utf-8")).hexdigest()[:16],
        "source": clip.source,
    } for clip in clips]


def write_manifest(clips: list[Clip], path: str | Path) -> None:
    rows = manifest_rows(clips)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resample_audio(wav: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """float32 单声道重采样，复用项目里的多相 FIR。"""
    if source_rate == target_rate:
        return np.asarray(wav, dtype=np.float32)
    pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16)
    target = resample(pcm, source_rate, target_rate)
    return (target.astype(np.float32) / 32768.0).astype(np.float32)


def load_audio(clip: Clip, sample_rate: int) -> np.ndarray:
    """读 WAV，转单声道 float32，并重采样到指定采样率。"""
    audio, source_rate = sf.read(clip.path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return resample_audio(audio, source_rate, sample_rate)
