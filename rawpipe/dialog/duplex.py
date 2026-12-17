"""全双工端到端协议：持续输入/持续输出，不套用 TurnEngine 的单轮接口。

模型自己决定什么时候开口、插话和回答，所以事件只有用户起停、决策、文本、音频、
回复开始/完成、停播请求和错误。会话运行循环见 duplex_session.py。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol, runtime_checkable

from ..core.config import SessionConfig


class DuplexSessionError(RuntimeError):
    """全双工会话或协议出错。"""


@dataclass(frozen=True)
class SpeechStarted:
    audio_start_ms: int | None = None
    item_id: str | None = None


@dataclass(frozen=True)
class SpeechStopped:
    audio_end_ms: int | None = None
    item_id: str | None = None


@dataclass(frozen=True)
class Decision:
    frame: int
    playback: bool
    waiting: bool = False
    action: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ResponseStarted:
    turn: int
    response_id: str


@dataclass(frozen=True)
class TranscriptDelta:
    response_id: str
    text: str
    delta: str = ""


@dataclass(frozen=True)
class AudioFrame:
    response_id: str
    pcm: bytes
    rate: int
    sample_start: int
    sample_end: int
    turn: int | None = None
    item_id: str | None = None


@dataclass(frozen=True)
class ResponseDone:
    turn: int
    response_id: str
    status: str
    transcript: str = ""
    played_samples: int | None = None
    reason: str | None = None


@dataclass(frozen=True)
class StopRequested:
    turn: int
    response_id: str | None
    played_samples: int | None
    emitted_samples: int | None
    reason: str


@dataclass(frozen=True)
class SessionError:
    message: str
    code: str | None = None


DuplexEvent = (
    SpeechStarted | SpeechStopped | Decision | ResponseStarted | TranscriptDelta
    | AudioFrame | ResponseDone | StopRequested | SessionError
)


@runtime_checkable
class DuplexSession(Protocol):
    async def open(self) -> None: ...

    async def feed(self, frame: bytes) -> None: ...

    def events(self) -> AsyncIterator[DuplexEvent]: ...

    async def confirm_playback(self, played_samples: int) -> None: ...

    async def close(self) -> None: ...


@runtime_checkable
class DuplexEngine(Protocol):
    @property
    def sample_rate(self) -> int: ...

    @property
    def supports_proactive(self) -> bool: ...

    def open_session(self, *, config: SessionConfig) -> DuplexSession: ...

    def close(self) -> None: ...
