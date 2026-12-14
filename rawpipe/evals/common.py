"""评测共用的小工具：合成 16k 音频、裁静音、量电平、存 JSON、用 Silero 求 oracle。"""

import json
from pathlib import Path

import numpy as np

from ..audio.format import (
    SAMPLE_RATE,
    db_to_gain,
    float_to_pcm,
    iter_frames,
    resample,
    rms_db,
)
from ..audio.format import trim_silence as trim_silence_array
from ..audio.sim import silence
from ..endpointing.detector import segments_from_flags
from ..endpointing.vad import SileroVAD


def synth_16k(tts, text: str) -> bytes:
    """用 kokoro 合成一句话，转成 16k 单声道 16bit。"""
    pcm = tts.synth_sync(text)
    x = np.frombuffer(pcm, np.int16)
    return np.round(resample(x, tts.sample_rate, SAMPLE_RATE)).astype(np.int16).tobytes()


def use_voice(tts, name: str) -> None:
    tts.set_speaker(name)


def trim_silence(pcm: bytes, floor_db: float = -45.0, keep_sec: float = 0.03) -> bytes:
    """裁掉一段音频首尾的静音，两头各留 keep_sec。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    return float_to_pcm(trim_silence_array(x, SAMPLE_RATE, floor_db, keep_sec))


def utterance_pcm(tts, text: str, pause: float | None) -> bytes:
    """合成一句。「|」处分成几段分别合成，中间拼 pause 秒静音。

    每段合成出来的音频首尾各带约 0.1 秒静音，不裁掉的话实际停顿会比 pause 长出 0.15–0.35 秒，
    标签就和事实对不上了。所以拼接之前先裁掉每段首尾的静音。
    """
    parts = text.split("|")
    tracks = []
    for j, part in enumerate(parts):
        clip = synth_16k(tts, part)
        tracks.append(trim_silence(clip) if len(parts) > 1 else clip)
        if j < len(parts) - 1:
            tracks.append(silence(pause))
    return b"".join(tracks)


def level_in_speech(buf: np.ndarray, segs: list[list[float]]) -> float:
    """一条声轨在指定的那几段时间里的电平。"""
    picked = np.concatenate([buf[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)] for a, b in segs]) if segs else buf[:0]
    return rms_db(picked.astype(np.int16).tobytes())


def lead_silence(pcm: bytes) -> float:
    """一段音频开头有多长的静音（到第一个高于 -45dBFS 的采样点）。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    loud = np.flatnonzero(np.abs(x) > db_to_gain(-45.0))
    return loud[0] / SAMPLE_RATE if len(loud) else 0.0


def active_range(buf: np.ndarray) -> list[list[float]]:
    """一条声轨里有信号的时间范围 [[起点秒, 终点秒]]；全是 0 就返回空。"""
    idx = np.flatnonzero(buf)
    return [[idx[0] / SAMPLE_RATE, (idx[-1] + 1) / SAMPLE_RATE]] if len(idx) else []


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mean(xs: list) -> float | None:
    return float(np.mean(xs)) if len(xs) else None


def oracle_segments(model_path: Path, pcm: bytes) -> list[list[float]]:
    """离线跑一遍 Silero，得到「哪里真的有人声」：[[起点秒, 终点秒], ...]。

    间隔小于 0.1 秒的段合并成一段（Silero 在句内的小停顿处会抖一下）。
    """
    vad = SileroVAD(model_path)
    flags = [vad.feed(f) for f in iter_frames(pcm)]
    merged: list[list[float]] = []
    for a, b in segments_from_flags(flags):
        if merged and a - merged[-1][1] < 0.1:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged
