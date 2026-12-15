"""音频输出端：AudioSink 负责消费下行帧并「播出去」。

接口：sample_rate（下行音频的采样率）、begin(turn_id)、write(pcm)、close()。
"""

import time
from pathlib import Path
from typing import Protocol

from .format import SAMPLE_RATE, SAMPLE_WIDTH, WaveWriter
from .sources import sleep_until


class AudioSink(Protocol):
    sample_rate: int

    async def begin(self, turn_id: int) -> None:
        """这一轮答案的第一帧即将写入。浏览器输出端用它把音频和轮次对上。"""
        ...

    async def write(self, pcm: bytes) -> None: ...

    async def close(self) -> None: ...


class FileSink:
    """把下行音频写成 WAV。

    realtime=True 时按实际播放速度消费帧（读到多少秒音频就花多少秒时间），
    这样下行队列的堆积情况和一个真实的声卡一致。realtime=False 只存文件。

    on_play(pcm, rate)：W2 加的回调，在每一帧「开始播」的时刻被调用（先回调，再睡到播完）。
    回声模拟靠它知道扬声器此刻在放什么。
    """

    def __init__(self, path: str | Path, sample_rate: int, realtime: bool = True,
                 on_play=None):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.realtime = realtime
        self.on_play = on_play
        self._writer: WaveWriter | None = None
        self._play_at = 0.0   # 「已播完」的帧在时间轴上走到哪里
        self.written = 0      # 一共写了多少个采样点

    async def begin(self, turn_id: int) -> None:
        pass

    async def write(self, pcm: bytes) -> None:
        if self._writer is None:
            self._writer = WaveWriter(self.path, self.sample_rate)
            self._play_at = time.perf_counter()
        self._writer.write(pcm)
        self.written += len(pcm) // SAMPLE_WIDTH
        if self.realtime:
            # 新的一帧要等前面的帧播完才开始；如果队列里已经没货了，就立刻开始播
            self._play_at = max(self._play_at, time.perf_counter())
            if self.on_play:
                self.on_play(pcm, self.sample_rate)
            await sleep_until(self._play_at + len(pcm) / SAMPLE_WIDTH / self.sample_rate)
        elif self.on_play:
            self.on_play(pcm, self.sample_rate)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class NullSink:
    """只计数不存文件，测试用。"""

    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self.frames = 0

    async def begin(self, turn_id: int) -> None:
        pass

    async def write(self, pcm: bytes) -> None:
        self.frames += len(pcm) // SAMPLE_WIDTH

    async def close(self) -> None:
        pass
