"""回合引擎接口：路线差异收在引擎里，会话只负责端点、状态机和打断。

路线 1（级联）和路线 2（单工端到端）共用同一套外部端点、状态机和打断；
每个方案实现 TurnEngine / EngineSession：

    open_session(prompt_source, config) -> EngineSession   一次会话一个
    EngineSession:
        open / close                会话级资源（端到端模型在这里重置 KV）
        begin_utterance             用户开口
        feed_utterance(frame)       喂一帧上行音频，返回 partial（端到端没有文本，返回空串）
        end_utterance(pcm)          判说完，收尾这一轮的输入
        prepare_utterance(...)      状态机里的异步准备（级联的二次识别）；慢操作不放在监听 worker 里
        reply(...)                  产出下行音频帧
        cancel()                    外部打断：停掉正在进行的生成
        generating / synthesizing   打断埋点用的在途状态
"""

from dataclasses import dataclass
from typing import AsyncIterator, Callable, Protocol, runtime_checkable

from ..core.config import SessionConfig
from ..core.tracing import TurnTrace
from ..services.emotion import EmotionResult
from ..services.llm import ToolRecord
from .conversation import Conversation
from .prompt import PromptSource, TurnPrompt


@dataclass(frozen=True)
class Utterance:
    """一轮用户语音：整句 16k/16bit/单声道 PCM（句尾多余静音已裁）；text 只有级联链路有。"""

    pcm: bytes
    text: str | None = None
    audio_emotion: EmotionResult | None = None


@dataclass(frozen=True)
class ReplyAudio:
    """下行的一帧音频（引擎采样率、16bit 单声道、20ms）。part_id 相同的帧属于同一句/段。"""

    pcm: bytes
    part: str
    part_id: int
    filler: bool = False


StopCheck = Callable[[], bool]


@runtime_checkable
class EngineSession(Protocol):
    @property
    def generating(self) -> bool: ...

    @property
    def synthesizing(self) -> bool: ...

    async def open(self) -> None: ...

    async def close(self) -> None: ...

    def begin_utterance(self) -> None: ...

    async def feed_utterance(self, frame: bytes) -> str: ...

    async def end_utterance(self, pcm: bytes) -> Utterance: ...

    async def prepare_utterance(self, utterance: Utterance, *, trace: TurnTrace) -> Utterance: ...

    def reply(self, utterance: Utterance, *, trace: TurnTrace, config: SessionConfig,
              conversation: Conversation, should_stop: StopCheck,
              tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]: ...

    def reply_proactive(self, turn_prompt: TurnPrompt, *, trace: TurnTrace, config: SessionConfig,
                        conversation: Conversation, should_stop: StopCheck,
                        tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]: ...

    async def cancel(self) -> None: ...


@runtime_checkable
class TurnEngine(Protocol):
    @property
    def sample_rate(self) -> int: ...

    @property
    def supports_proactive(self) -> bool: ...

    def open_session(self, *, prompt_source: PromptSource | None, config: SessionConfig) -> EngineSession: ...
