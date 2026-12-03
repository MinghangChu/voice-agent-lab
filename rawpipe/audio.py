"""音频格式常量、切帧、WAV 读写、重采样。"""

import math
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

# 上行（麦克风 -> STT）的音频格式
SAMPLE_RATE = 16000          # 采样率
SAMPLE_WIDTH = 2             # 16bit
CHANNELS = 1                 # 单声道
FRAME_SAMPLES = 512          # 每帧 512 点 = 32ms
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE

# 下行（TTS -> 播放）每帧 20ms。真实声卡通常也是按 10~20ms 一帧取数
PLAY_FRAME_SEC = 0.02


def pcm_to_float(pcm: bytes) -> np.ndarray:
    """int16 PCM -> float32，范围 [-1, 1)。"""
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def float_to_pcm(x: np.ndarray) -> bytes:
    """float -> int16 PCM。"""
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def iter_frames(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> Iterator[bytes]:
    """把一段 PCM 切成定长帧，最后一帧可能不足。"""
    for i in range(0, len(pcm), frame_bytes):
        yield pcm[i:i + frame_bytes]


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """多相 FIR 重采样，带抗混叠滤波。输入输出都是 int16。"""
    g = math.gcd(src_rate, dst_rate)
    up, down = dst_rate // g, src_rate // g
    if up == down:
        return x
    x = x.astype(np.float64)
    max_rate = max(up, down)
    n_taps = 2 * 64 * max_rate + 1
    t = np.arange(n_taps) - (n_taps - 1) / 2
    # 理想低通 np.sinc(t / max_rate) 的截止频率正好在输出奈奎斯特频率上，
    # 滤波器有过渡带，靠近截止的频率滤不干净，所以把截止频率往下降 20%
    h = np.sinc(0.8 * t / max_rate) * np.blackman(n_taps)
    h *= up / h.sum()
    upsampled = np.zeros(len(x) * up)
    upsampled[::up] = x
    return np.convolve(upsampled, h, mode="same")[::down]


def read_wav_16k_mono(path: str | Path) -> bytes:
    """读任意 WAV，转成 16k 单声道 16bit PCM。"""
    with wave.open(str(path)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: 只支持 16bit，实际 {width * 8}bit")
    x = np.frombuffer(raw, np.int16)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1).round().astype(np.int16)
    if rate != SAMPLE_RATE:
        x = np.round(resample(x, rate, SAMPLE_RATE)).astype(np.int16)
    return x.tobytes()


class WaveWriter:
    """流式写 16bit 单声道 WAV。"""

    def __init__(self, path: str | Path, sample_rate: int):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._w = wave.open(str(path), "wb")
        self._w.setnchannels(CHANNELS)
        self._w.setsampwidth(SAMPLE_WIDTH)
        self._w.setframerate(sample_rate)
        self.sample_rate = sample_rate
        self.frames = 0

    def write(self, pcm: bytes) -> None:
        self._w.writeframes(pcm)
        self.frames += len(pcm) // SAMPLE_WIDTH

    @property
    def seconds(self) -> float:
        return self.frames / self.sample_rate

    def close(self) -> None:
        self._w.close()
