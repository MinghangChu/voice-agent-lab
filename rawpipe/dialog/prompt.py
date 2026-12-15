"""每轮系统提示词的来源。

`run_session` 只认 `PromptSource`：聊天/售后用固定的 `StaticPrompt`，陪伴场景由
`Companion` 按用户的人设和记忆生成。提示词的组装因此只有一处，不散在 LLM 和会话里。
"""

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from ..services.emotion import EmotionResult
from ..services.llm import Message


@dataclass(frozen=True)
class SpeechStyle:
    """这一轮回复的语音风格；目前只有语速。"""
    speed: float = 1.0


@dataclass(frozen=True)
class TurnPrompt:
    """这一轮的系统提示词、可选的检索信息（写进 trace）、分段耗时和语音风格。"""
    system: str
    trace: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    speech: SpeechStyle = field(default_factory=SpeechStyle)


class PromptSource(Protocol):
    async def for_turn(self, user_text: str, recent: Sequence[Message], *,
                       audio_emotion: EmotionResult | None = None) -> TurnPrompt: ...

    async def opener(self, recent: Sequence[Message]) -> TurnPrompt | None: ...


@dataclass(frozen=True)
class StaticPrompt:
    """固定系统提示词，用于 chat 和 support 场景。"""
    system: str

    async def for_turn(self, user_text: str, recent: Sequence[Message], *,
                       audio_emotion: EmotionResult | None = None) -> TurnPrompt:
        return TurnPrompt(self.system)

    async def opener(self, recent: Sequence[Message]) -> TurnPrompt | None:
        return None
