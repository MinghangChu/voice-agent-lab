"""W7 的音频切片、TTS WAV 合并与多轮试听文件生成。"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from rawpipe.audio.format import read_wav_16k_mono, write_wav

SAMPLE_RATE_16K = 16000


class AudioError(RuntimeError):
    """音频为空、格式不一致或目录里没有 TTS 输出。"""


def write_audio(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate)


def audio_duration_sec(path: Path) -> float:
    return float(sf.info(path).duration)


def split_wav_16k(
    path: Path,
    out_dir: Path,
    *,
    prefix: str = "chunk",
    chunk_sec: float = 1.0,
) -> list[Path]:
    """把任意 WAV 转成 16k 单声道，按固定时长切片；最后一片补零到整片。"""

    if chunk_sec <= 0:
        raise ValueError("chunk_sec must be positive")
    pcm = read_wav_16k_mono(path)
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        raise AudioError(f"{path}: empty audio")
    chunk_samples = int(round(chunk_sec * SAMPLE_RATE_16K))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Path] = []
    for index, start in enumerate(range(0, samples.size, chunk_samples)):
        chunk = samples[start:start + chunk_samples]
        if chunk.size < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - chunk.size))
        output = out_dir / f"{prefix}_{index:04d}.wav"
        write_wav(output, chunk.astype(np.int16, copy=False).tobytes(), SAMPLE_RATE_16K)
        chunks.append(output)
    return chunks


def tts_wav_files(round_dir: Path) -> list[Path]:
    wav_dir = Path(round_dir) / "tts_wav"
    if not wav_dir.is_dir():
        return []
    files: list[tuple[int, Path]] = []
    for path in wav_dir.glob("wav_*.wav"):
        try:
            index = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        files.append((index, path))
    return [path for _, path in sorted(files)]


def _read_mono(path: Path) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, int(sample_rate)


def read_tts_wavs(round_dir: Path) -> tuple[np.ndarray, int]:
    files = tts_wav_files(round_dir)
    if not files:
        raise AudioError(f"{round_dir}: no tts_wav/wav_*.wav")
    chunks: list[np.ndarray] = []
    sample_rate: int | None = None
    for path in files:
        data, rate = _read_mono(path)
        if sample_rate is None:
            sample_rate = rate
        elif rate != sample_rate:
            raise AudioError(f"{path}: sample rate {rate} != {sample_rate}")
        chunks.append(data)
    return np.concatenate(chunks), sample_rate


def _resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return x
    factor = gcd(src_rate, dst_rate)
    return resample_poly(x, dst_rate // factor, src_rate // factor)


def concat_audio_files(
    files: list[Path], output: Path, *, sample_rate: int = 24000
) -> None:
    """按顺序拼接音频，统一重采样到 sample_rate；用于生成 dialogue.wav。"""

    chunks: list[np.ndarray] = []
    for path in files:
        data, rate = _read_mono(path)
        chunks.append(_resample(data, rate, sample_rate))
    if not chunks:
        raise AudioError("no audio files to concatenate")
    write_audio(output, np.concatenate(chunks), sample_rate)
