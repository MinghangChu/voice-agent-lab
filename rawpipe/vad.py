"""VAD：判断一帧音频里有没有人声。

接口（两个成员）：
    feed(frame) -> bool   喂一帧（16k、16bit、单声道、32ms），返回这一帧算不算语音
    reset()               清掉内部状态
    last                  上一帧的分数。Silero 是 0~1 的概率，能量 VAD 是 dBFS

阈值和防抖不在这里做，在 endpoint.py 的端点检测器里。
VAD 只回答「这一帧有没有声音」，「开口」「说完」是端点检测器的事。

三个实现：
    EnergyVAD   能量 VAD，自己写的，不依赖模型。用来对照和兜底
    SileroVAD   Silero VAD 的 ONNX 模型，CPU 上逐帧推理
    FakeVAD     按脚本返回真假，测试状态机用
"""

import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .audio import FRAME_SAMPLES


@runtime_checkable
class VAD(Protocol):
    last: float
    threshold: float | None     # Silero 的概率门槛；其它实现没有可调的阈值，为 None

    def feed(self, frame: bytes) -> bool: ...

    def reset(self) -> None: ...


def rms_db(pcm: bytes) -> float:
    """一帧 int16 PCM 的 RMS，换算成 dBFS。全静音约 -180dB。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float64) / 32768.0
    return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


class EnergyVAD:
    """能量 VAD：帧能量比噪声底高多少来判有没有声。

    噪声底一直在跟：帧能量比它低就快速下压，比它高就缓慢上浮。
    开口门限和收口门限分开（滞回），避免在阈值附近来回跳。
    """

    def __init__(self, on_db: float = 10.0, off_db: float = 6.0, max_floor_db: float = -40.0):
        self.on_db = on_db
        self.off_db = off_db
        self.max_floor_db = max_floor_db     # 噪声底的初始值最高取到这里（第一帧如果很响，不拿它当噪声底）
        self._floor: float | None = None
        self._speech = False
        self.last = -180.0
        self.threshold = None

    def reset(self) -> None:
        self._floor = None
        self._speech = False

    def feed(self, frame: bytes) -> bool:
        db = rms_db(frame)
        self.last = db
        floor = self._floor
        if floor is None:
            floor = min(db, self.max_floor_db)
        elif db < floor:
            floor += 0.3 * (db - floor)       # 比噪声底低：快速下压
        else:
            # 比噪声底高：缓慢上浮（0.05dB/帧 ≈ 1.5dB/s）。说话的几秒里只会上浮几 dB，够不到开口门限；
            # 但持续的背景噪声会被跟上去。这里不能再拿 max_floor_db 封顶，否则比它高的噪声整段都算有声
            floor = min(floor + 0.05, db)
        self._floor = floor
        if self._speech:
            self._speech = db >= floor + self.off_db
        else:
            self._speech = db >= floor + self.on_db
        return self._speech


class SileroVAD:
    """Silero VAD（ONNX，CPU）。一帧 512 点正好是模型的输入长度。

    模型的输入：input (1, 512)、state (2, 1, 128)、sr = 16000；输出：output (1, 1) 概率、stateN。
    state 是模型的循环状态，上一帧的结果会影响这一帧，所以每句话说完要 reset 一次。
    开口门限和收口门限分开：概率高于 threshold 算有声，回落到 threshold - 0.15 以内才算无声。
    """

    def __init__(self, model_path: str | Path, threshold: float = 0.5):
        import onnxruntime as ort   # 延迟导入：用假实现时不需要装它

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.threshold = threshold
        self._sr = np.array(16000, dtype=np.int64)
        self._speech = False
        self.last = 0.0
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._speech = False

    def feed(self, frame: bytes) -> bool:
        x = np.frombuffer(frame, np.int16).astype(np.float32) / 32768.0
        if len(x) < FRAME_SAMPLES:                      # 最后一帧可能不足，补零
            x = np.pad(x, (0, FRAME_SAMPLES - len(x)))
        prob, self._state = self._sess.run(
            None, {"input": x[None, :], "state": self._state, "sr": self._sr})
        self.last = float(prob[0][0])
        if self._speech:
            self._speech = self.last >= self.threshold - 0.15
        else:
            self._speech = self.last >= self.threshold
        return self._speech


class FakeVAD:
    """按脚本返回真假：segments 是若干 (起点秒, 终点秒)，落在里面的帧算语音。

    时间按「喂进来的帧数 × 32ms」算，reset() 不清这个计数（测试里整段会话只有一个脚本）。
    """

    def __init__(self, segments: list[tuple[float, float]]):
        self.segments = segments
        self.n = 0
        self.last = 0.0
        self.threshold = None

    def reset(self) -> None:
        pass

    def feed(self, frame: bytes) -> bool:
        t = self.n * 0.032
        self.n += 1
        hit = any(a <= t < b for a, b in self.segments)
        self.last = 1.0 if hit else 0.0
        return hit


def vad_cost(vad: VAD, pcm: bytes, repeat: int = 3) -> float:
    """逐帧跑一遍，返回单帧平均耗时（秒）。跑 repeat 遍取最后一遍，排除首次的初始化开销。"""
    from .audio import iter_frames

    frames = list(iter_frames(pcm))
    cost = 0.0
    for _ in range(repeat):
        vad.reset()
        t0 = time.perf_counter()
        for f in frames:
            vad.feed(f)
        cost = (time.perf_counter() - t0) / len(frames)
    return cost
