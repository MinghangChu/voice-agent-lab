"""音频输入端：AudioSource 负责产出上行帧（16k、16bit、单声道、每帧 32ms）。

接口只有一个：frames() 是一个异步生成器。换麦克风、换 WebSocket、换模拟麦克风，
会话都不用改。现有的实现：sim.SimMic（带回声的模拟麦克风）、server.MicSource（浏览器麦克风）。
"""

import asyncio
import time
from typing import AsyncIterator, Protocol


class AudioSource(Protocol):
    def frames(self) -> AsyncIterator[bytes]: ...


async def sleep_until(t: float) -> None:
    """睡到 perf_counter() == t。"""
    delay = t - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
