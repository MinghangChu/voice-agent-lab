"""音频输出端：AudioSink 负责消费下行帧并「播出去」。

接口：sample_rate（下行音频的采样率）、write(pcm)、close()。
"""

import asyncio
import time
from pathlib import Path
from typing import Protocol

from .audio import SAMPLE_RATE, SAMPLE_WIDTH, WaveWriter
from .sources import sleep_until


class AudioSink(Protocol):
    sample_rate: int

    async def write(self, pcm: bytes) -> None: ...

    async def close(self) -> None: ...


class FileSink:
    """把下行音频写成 WAV。

    realtime=True 时按实际播放速度消费帧（读到多少秒音频就花多少秒时间），
    这样下行队列的堆积情况和一个真实的声卡一致。realtime=False 只存文件。
    """

    def __init__(self, path: str | Path, sample_rate: int, realtime: bool = True):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.realtime = realtime
        self._writer: WaveWriter | None = None
        self._play_at = 0.0   # 「已播完」的帧在时间轴上走到哪里

    async def write(self, pcm: bytes) -> None:
        if self._writer is None:
            self._writer = WaveWriter(self.path, self.sample_rate)
            self._play_at = time.perf_counter()
        self._writer.write(pcm)
        duration = len(pcm) / SAMPLE_WIDTH / self.sample_rate
        if self.realtime:
            # 新的一帧要等前面的帧播完才开始；如果队列里已经没货了，就立刻开始播
            self._play_at = max(self._play_at, time.perf_counter()) + duration
            await sleep_until(self._play_at)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class NullSink:
    """只计数不存文件，测试用。"""

    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self.frames = 0

    async def write(self, pcm: bytes) -> None:
        self.frames += len(pcm) // SAMPLE_WIDTH

    async def close(self) -> None:
        pass
