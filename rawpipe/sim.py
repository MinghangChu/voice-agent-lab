"""回声模拟：一台「没有声卡的服务器」上的虚拟麦克风和虚拟扬声器。

真实场景里，扬声器放出来的声音会有一部分被麦克风录进去（回声）。回声消除（AEC）会压掉大部分，
但总有一点残留。这一路残留如果被 VAD 当成「用户开口」，助手就会打断自己——自打断。

本机没有声卡，所以用一个类把这件事模拟出来：

    SimMic.frames()       按实时速度产出「用户声 + 回声」的 16k 帧，当作 AudioSource
    SimMic.heard(pcm, rate)  Sink 每开始播一帧就调一次，把这一帧叠进「房间」缓冲区

两路声音用同一个时钟（perf_counter）对齐：麦克风第 i 帧覆盖的时间段是 [t0 + i*32ms, +32ms)，
heard() 按「现在 + echo_delay_sec」把播放的采样点写进同一个时间轴。

模拟不了的：真实房间的混响、扬声器和麦克风的非线性、回声延迟的抖动、AEC 本身。
echo_db 的含义是「播放信号的幅度乘以 10^(dB/20)」，-30 表示残留比播放电平低 30dB。
"""


import numpy as np

from .audio import FRAME_SAMPLES, FRAME_SEC, SAMPLE_RATE, resample
from .sources import sleep_until
from .tracing import now
from .audio import db_to_gain


def _to_16k_float(pcm: bytes, rate: int) -> np.ndarray:
    x = np.frombuffer(pcm, np.int16)
    if rate != SAMPLE_RATE:
        x = resample(x, rate, SAMPLE_RATE)
    return x.astype(np.float32)


def _extend(buf: np.ndarray, n: int) -> np.ndarray:
    """把缓冲区补零到至少 n 个采样点。"""
    return np.concatenate([buf, np.zeros(n - len(buf), np.float32)]) if len(buf) < n else buf


class SimMic:
    """模拟麦克风：用户声轨 + 助手播放声音的回声。实现 AudioSource 接口（只有 frames()）。

    user_pcm          用户声轨，16k 单声道 16bit；可以比整个会话短，后面补静音
    total_sec         整个会话多长。None 表示到用户声轨结束为止
    echo_db           回声衰减（dB）。None 表示不放回声（理想的 AEC）
    echo_delay_sec    从扬声器放出到麦克风收到的延迟
    """

    def __init__(self, user_pcm: bytes = b"", *, total_sec: float | None = None,
                 echo_db: float | None = -30.0, echo_delay_sec: float = 0.02):
        self.user = np.frombuffer(user_pcm, np.int16).astype(np.float32)
        self.total_sec = total_sec
        self.echo_db = echo_db
        self.echo_delay_sec = echo_delay_sec
        self.room = np.zeros(0, np.float32)      # 扬声器「放到房间里」的声音
        self.extra = np.zeros(0, np.float32)     # say() 临时加进去的用户语音
        self.heard_parts: list[np.ndarray] = []  # 麦克风实际产出的每一帧
        self.t0 = 0.0
        self.stopped = False                    # 置 True：产完当前这一帧就结束（测试里提前收尾用）

    # 扬声器这一侧
    def heard(self, pcm: bytes, rate: int) -> None:
        """Sink 的 on_play 回调：一帧开始播了。"""
        if self.echo_db is None:
            return
        x = _to_16k_float(pcm, rate) * db_to_gain(self.echo_db)
        start = self._pos(self.echo_delay_sec)
        self.room = _extend(self.room, start + len(x))
        self.room[start:start + len(x)] += x

    # 用户这一侧
    def say(self, pcm_16k: bytes, delay_sec: float = 0.0) -> float:
        """在 delay_sec 之后往麦克风里加一段用户语音。必须在 frames() 开始之后调用。

        返回这段语音在麦克风时间轴上的起点（秒）。
        """
        x = np.frombuffer(pcm_16k, np.int16).astype(np.float32)
        start = self._pos(delay_sec)
        self.extra = _extend(self.extra, start + len(x))
        self.extra[start:start + len(x)] += x
        return start / SAMPLE_RATE

    def _pos(self, delay_sec: float) -> int:
        return int(round((now() - self.t0 + delay_sec) * SAMPLE_RATE))

    # AudioSource
    async def frames(self):
        n = len(self.user)
        if self.total_sec is not None:
            n = max(n, int(self.total_sec * SAMPLE_RATE))
        self.t0 = now()
        empty = np.zeros(0, np.float32)
        i = 0
        while i * FRAME_SAMPLES < n and not self.stopped:
            await sleep_until(self.t0 + (i + 1) * FRAME_SEC)
            s = i * FRAME_SAMPLES

            def seg(buf: np.ndarray) -> np.ndarray:
                return buf[s:s + FRAME_SAMPLES] if s < len(buf) else empty

            mixed = np.zeros(FRAME_SAMPLES, np.float32)
            for buf in (self.user, self.room, self.extra):
                piece = seg(buf)
                mixed[:len(piece)] += piece
            self.heard_parts.append(mixed)
            yield np.clip(mixed, -32768, 32767).astype(np.int16).tobytes()
            i += 1

    # 观测
    @property
    def heard_pcm(self) -> bytes:
        """麦克风产出过的全部音频（含回声），存成文件可以直接听。"""
        return b"".join(np.clip(m, -32768, 32767).astype(np.int16).tobytes() for m in self.heard_parts)

    @property
    def echo_pcm(self) -> bytes:
        """只有回声的那一路。"""
        return self._trim(self.room)

    @property
    def extra_pcm(self) -> bytes:
        return self._trim(self.extra)

    @staticmethod
    def _trim(buf: np.ndarray) -> bytes:
        return np.clip(buf, -32768, 32767).astype(np.int16).tobytes()


def silence(sec: float) -> bytes:
    """sec 秒的 16k 单声道静音。"""
    return bytes(int(sec * SAMPLE_RATE) * 2)
