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


def frames_for(sec: float) -> int:
    """sec 秒对应多少帧（至少 1 帧）。"""
    return max(1, round(sec / FRAME_SEC))


def rms_db(pcm: bytes) -> float:
    """一段 int16 PCM 的 RMS，单位 dBFS。数字静音是 -180dB。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float64) / 32768.0
    if not len(x):
        return -180.0
    return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def float_to_pcm(x: np.ndarray) -> bytes:
    """float -> int16 PCM。"""
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def iter_frames(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> Iterator[bytes]:
    """把一段 PCM 切成定长帧，最后一帧可能不足。"""
    for i in range(0, len(pcm), frame_bytes):
        yield pcm[i:i + frame_bytes]


def trim_silence(x: np.ndarray, sample_rate: int, threshold_db: float = -45.0,
                 margin_sec: float = 0.02) -> np.ndarray:
    """裁掉首尾的数字静音，首尾各保留 margin_sec 的余量。

    torch 版 kokoro 每句会带约 0.4s 前静音 + 0.7s 后静音（实测电平约 -100dB）。
    有声/无声按 10ms 一帧的 RMS 判断，阈值默认 -45dB（语音约 -18dB，余量很大）。
    整段都是静音时返回空数组。
    """
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    frame = max(1, int(sample_rate * 0.01))
    n = x.size // frame
    if n == 0:
        return x
    frames = x[:n * frame].reshape(n, frame).astype(np.float64)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)
    voiced = np.flatnonzero(db > threshold_db)
    if voiced.size == 0:
        return x[:0]
    start = max(0, int(voiced[0] * frame - margin_sec * sample_rate))
    end = min(x.size, int((voiced[-1] + 1) * frame + margin_sec * sample_rate))
    return x[start:end]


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


def _read_wav(path: str | Path) -> tuple[int, int, int, int, bytes]:
    """读 WAV（RIFF）文件，返回 (格式码, 采样率, 声道数, 每个采样的字节数, 采样数据)。

    格式码 1 = 整数 PCM，3 = IEEE 浮点。不用标准库的 wave：它遇到浮点格式直接报
    unknown format: 3，而评测集的音频大多是 32bit 浮点。
    """
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise ValueError(f"{path}: 不是 WAV 文件")
        fmt = data = None
        while True:
            h = f.read(8)
            if len(h) < 8:
                break
            cid, size = h[:4], int.from_bytes(h[4:], "little")
            body = f.read(size)                         # 块的长度不可信时（RF64），读到文件末尾为止
            if len(body) < size:
                break
            f.seek(size & 1, 1)                         # 块的长度是奇数时后面补一个字节
            if cid == b"fmt ":
                fmt = body
            elif cid == b"data":
                data = body
    if fmt is None or len(fmt) < 16 or data is None:
        raise ValueError(f"{path}: WAV 文件里没有 fmt 块或 data 块")
    tag = int.from_bytes(fmt[:2], "little")
    if tag == 0xFFFE and len(fmt) >= 26:                # WAVE_FORMAT_EXTENSIBLE：真正的格式码在 SubFormat 里
        tag = int.from_bytes(fmt[24:26], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    width = int.from_bytes(fmt[14:16], "little") // 8
    return tag, rate, channels, width, data


def read_wav_16k_mono(path: str | Path) -> bytes:
    """读任意 WAV，转成 16k 单声道 16bit PCM。支持 16bit 整数和 32bit 浮点两种采样。"""
    tag, rate, channels, width, raw = _read_wav(path)
    if tag == 1 and width == 2:
        x = np.frombuffer(raw, np.int16).copy()
    elif tag == 3 and width == 4:
        # 浮点范围是 [-1, 1)。多数评测集的音频是这种格式
        x = (np.clip(np.frombuffer(raw, "<f4"), -1.0, 1.0) * 32767).round().astype(np.int16)
    else:
        kind = "浮点" if tag == 3 else "整数"
        raise ValueError(f"{path}: 只支持 16bit 整数或 32bit 浮点，实际是 {width * 8}bit {kind}")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1).round().astype(np.int16)
    if rate != SAMPLE_RATE:
        x = np.round(resample(x, rate, SAMPLE_RATE)).astype(np.int16)
    return x.astype(np.int16, copy=False).tobytes()


def read_wav_mono16(path: str | Path) -> tuple[bytes, int]:
    """读 WAV 并转成单声道 16bit PCM，保留原采样率。返回 (pcm, 采样率)。

    支持 16bit 整数和 32bit 浮点；多声道取平均。端到端模型的 TTS 输出用它读帧。
    """
    tag, rate, channels, width, raw = _read_wav(path)
    if tag == 1 and width == 2:
        x = np.frombuffer(raw, np.int16).copy()
    elif tag == 3 and width == 4:
        x = (np.clip(np.frombuffer(raw, "<f4"), -1.0, 1.0) * 32767).round().astype(np.int16)
    else:
        kind = "浮点" if tag == 3 else "整数"
        raise ValueError(f"{path}: 只支持 16bit 整数或 32bit 浮点，实际是 {width * 8}bit {kind}")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1).round().astype(np.int16)
    return x.astype(np.int16, copy=False).tobytes(), rate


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


def write_wav(path: str | Path, pcm: bytes, rate: int = SAMPLE_RATE) -> None:
    """把一段 16bit 单声道 PCM 写成 WAV。"""
    w = WaveWriter(path, rate)
    w.write(pcm)
    w.close()
