"""路线 3 的 VAD 输入门控：只在助手播放期间和尾音保护窗口内生效。

门控只改写送给全双工模型的音频帧，不判定回合、不产生任何端点/utterance 事件：
- 播放/尾音窗口内，VAD + 能量门槛判断每帧是否像用户语音；
- 固定前瞻缓冲（guard.min_speech_sec）确认连续语音后，把缓冲帧按序放行；
- 未确认的帧（回声、背景）用同长度静音帧占位，保持输入时间轴连续；
- 窗口外原样放行，不调用 VAD。

同一帧输入在窗口内最多产出一帧输出；窗口结束时把缓冲里剩下的帧一次放完。
"""

from __future__ import annotations

from collections import deque
from typing import Callable

from ..audio.format import frames_for, rms_db
from ..core.config import BargeGuard
from ..core.tracing import now
from .vad import VAD


class VadInputGate:
    def __init__(self, vad: VAD, guard: BargeGuard, *, clock: Callable[[], float] = now):
        self._vad = vad
        self._guard = guard
        self._clock = clock
        self._lookahead = frames_for(guard.min_speech_sec)
        self._base_threshold = vad.threshold
        self._active = False
        self._playing = False
        self._tail_deadline: float | None = None
        self._buffer: deque[tuple[bytes, bool]] = deque()
        self._confirmed = False

    def notify_playback(self, playing: bool) -> None:
        if playing:
            self._playing = True
            self._tail_deadline = None
            if not self._active:
                self._activate()
        else:
            self._playing = False
            if self._active:
                self._tail_deadline = self._clock() + self._guard.tail_sec

    def process(self, frame: bytes) -> list[bytes]:
        if self._active and not self._playing and self._tail_deadline is not None \
                and self._clock() >= self._tail_deadline:
            flushed = self._deactivate()
            return [*flushed, frame]
        if not self._active:
            return [frame]

        speech = bool(self._vad.feed(frame))
        if speech and self._guard.min_dbfs is not None and rms_db(frame) < self._guard.min_dbfs:
            speech = False
        self._buffer.append((frame, speech))
        if len(self._buffer) < self._lookahead:
            return []
        if all(speech for _, speech in self._buffer):
            self._confirmed = True
        elif not any(speech for _, speech in self._buffer):
            self._confirmed = False
        out, out_speech = self._buffer.popleft()
        if self._confirmed and out_speech:
            return [out]
        return [bytes(len(out))]

    def _activate(self) -> None:
        self._active = True
        self._base_threshold = self._vad.threshold
        if self._guard.vad_threshold is not None:
            self._vad.threshold = self._guard.vad_threshold
        self._vad.reset()
        self._buffer.clear()
        self._confirmed = False

    def _deactivate(self) -> list[bytes]:
        outputs = [
            frame if self._confirmed and speech else bytes(len(frame))
            for frame, speech in self._buffer
        ]
        self._buffer.clear()
        self._confirmed = False
        self._active = False
        self._playing = False
        self._tail_deadline = None
        self._vad.reset()
        self._vad.threshold = self._base_threshold
        return outputs
