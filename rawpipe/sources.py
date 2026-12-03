"""音频输入端：AudioSource 负责产出上行帧（16k、16bit、单声道、每帧 32ms）。

接口只有一个：frames() 是一个异步生成器。换麦克风、换 WebSocket、换文件，
管道都不用改。
"""

import asyncio
import time
from pathlib import Path
from typing import AsyncIterator, Protocol

from .audio import FRAME_SEC, iter_frames, read_wav_16k_mono


class AudioSource(Protocol):
    def frames(self) -> AsyncIterator[bytes]: ...


async def sleep_until(t: float) -> None:
    """睡到 perf_counter() == t。"""
    delay = t - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)


class FileSource:
    """按实时速度推送一个 WAV 文件，模拟「麦克风正在采到声音」。

    realtime=False 时一口气全部推完，测试用。
    """

    def __init__(self, path: str | Path, realtime: bool = True):
        self.path = Path(path)
        self.realtime = realtime
        self.pcm: bytes | None = None

    async def frames(self) -> AsyncIterator[bytes]:
        loop = asyncio.get_running_loop()
        if self.pcm is None:
            self.pcm = await loop.run_in_executor(None, read_wav_16k_mono, self.path)
        start = time.perf_counter()
        for i, frame in enumerate(iter_frames(self.pcm)):
            yield frame
            if self.realtime:
                # 第 i 帧应该在 start + (i+1)*FRAME_SEC 时刻被采到
                await sleep_until(start + (i + 1) * FRAME_SEC)
