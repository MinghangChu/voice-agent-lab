"""路线 1：级联链路引擎（流式 ASR + LLM/TTS）。

原有会话里的识别收尾、二次识别、提示词、工具调用、切句和合成逻辑都在这里；
会话状态机只通过 EngineSession 接口调用。行为与重构前保持一致。
"""

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Sequence

from ..companion.service import CompanionBackend
from ..core.config import SessionConfig
from ..core.tracing import TraceEvent, TurnTrace, now
from ..services.emotion import EmotionModel, EmotionResult
from ..services.llm import LLM, Message, ToolRecord
from ..services.speech_emotion import SpeechEmotionModel
from ..services.stt import STT, OfflineSTT
from ..services.tts import TTS, Backchannel, Filler
from .agent import Agent, Retrieved, ToolCalled, ToolCallStarted
from .conversation import Conversation
from .engine import EngineSession, ReplyAudio, StopCheck, Utterance
from .prompt import PromptSource, TurnPrompt
from .sentence import SentenceSplitter

PROACTIVE_PROMPT = "（新会话开始，用户还没有说话。）"


@dataclass
class CascadeEngine:
    """路线 1 的服务集合；每个会话产出一个 CascadeSession。"""

    stt: STT
    llm: LLM
    tts: TTS
    agent: Agent
    two_pass: OfflineSTT | None = None
    filler: Filler | None = None
    prompt_source: PromptSource | None = None
    companion: CompanionBackend | None = None
    emotion: EmotionModel | None = None
    speech_emotion: SpeechEmotionModel | None = None
    backchannel: Backchannel | None = None
    supports_proactive = True

    @property
    def sample_rate(self) -> int:
        return self.tts.sample_rate

    def require_prompt_source(self) -> PromptSource:
        """取静态提示词。陪伴场景没有它（由 Companion 按用户生成），不能走这里。"""
        if self.prompt_source is None:
            raise RuntimeError("这个 Services 没有静态提示词；陪伴场景要用 Companion 生成")
        return self.prompt_source

    def open_session(self, *, prompt_source: PromptSource | None, config: SessionConfig) -> EngineSession:
        source = prompt_source if prompt_source is not None else self.prompt_source
        if source is None:
            raise RuntimeError("级联会话需要 PromptSource")
        return CascadeSession(self, source)


class CascadeSession:
    def __init__(self, engine: CascadeEngine, prompt_source: PromptSource):
        self.engine = engine
        self.prompt_source = prompt_source

    @property
    def generating(self) -> bool:
        return self.engine.llm.generating

    @property
    def synthesizing(self) -> bool:
        return self.engine.tts.synthesizing

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    def begin_utterance(self) -> None:
        self.engine.stt.reset()

    async def feed_utterance(self, frame: bytes) -> str:
        return await self.engine.stt.feed(frame)

    async def end_utterance(self, pcm: bytes) -> Utterance:
        text = await self.engine.stt.finish()
        return Utterance(pcm=pcm, text=text)

    async def prepare_utterance(self, utterance: Utterance, *, trace: TurnTrace) -> Utterance:
        two_pass = self.engine.two_pass
        speech_emotion = self.engine.speech_emotion
        text = utterance.text or ""

        async def finish_asr() -> str:
            if two_pass is not None and text.strip() and utterance.pcm:
                # 第二遍：离线模型看完整句话。放在状态机里跑而不是监听 worker 里，
                # 这样等它的这 100ms 里 VAD 照样在判开口，新的 speech_start 只是排队等着
                t0 = now()
                alt = await two_pass.recognize(utterance.pcm)
                trace.busy("stt2", now() - t0)
                trace.mark(TraceEvent.ASR_2PASS)
                trace.text["asr_2pass_ms"] = round((now() - t0) * 1000, 1)
                trace.text["asr_1pass"] = text
                if alt.strip():
                    return alt
                trace.text["asr_2pass_note"] = "第二遍没有结果，保留流式结果"
            return text

        async def classify_audio() -> EmotionResult | None:
            if speech_emotion is None or not text.strip() or not utterance.pcm:
                return None
            t0 = now()
            result = await asyncio.to_thread(speech_emotion.classify, utterance.pcm)
            trace.busy("speech_emotion", now() - t0)
            return result

        text, audio_emotion = await asyncio.gather(finish_asr(), classify_audio())
        trace.text["asr_text"] = text
        trace.text["n_user_chars"] = len(text)
        trace.mark(TraceEvent.ASR_FINAL)
        trace.mark(TraceEvent.UTTERANCE_READY)
        return Utterance(pcm=utterance.pcm, text=text, audio_emotion=audio_emotion)

    async def cancel(self) -> None:
        # 级联的线程靠 ctx.stop 停止开关退出，不需要额外取消服务端任务
        pass

    async def reply(self, utterance: Utterance, *, trace: TurnTrace, config: SessionConfig,
                    conversation: Conversation, should_stop: StopCheck,
                    tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        async for chunk in self._reply_stream(utterance.text or "", trace, config, conversation,
                                               should_stop, tool_log, turn_prompt=None,
                                               audio_emotion=utterance.audio_emotion):
            yield chunk

    async def reply_proactive(self, turn_prompt: TurnPrompt, *, trace: TurnTrace, config: SessionConfig,
                              conversation: Conversation, should_stop: StopCheck,
                              tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        async for chunk in self._reply_stream(PROACTIVE_PROMPT, trace, config, conversation,
                                               should_stop, tool_log, turn_prompt=turn_prompt):
            yield chunk

    async def _reply_stream(self, prompt: str, trace: TurnTrace, config: SessionConfig,
                            conversation: Conversation, should_stop: StopCheck,
                            tool_log: list[ToolRecord], *,
                            turn_prompt: TurnPrompt | None,
                            audio_emotion: EmotionResult | None = None) -> AsyncIterator[ReplyAudio]:
        engine = self.engine
        trace.text["prompt"] = prompt
        splitter = SentenceSplitter(first_max=config.splitter.first_max, soft_min=config.splitter.soft_min,
                                    by_word=config.lang == "en")
        history = conversation.recent(config.history_turns)
        t0_prompt = now()
        if turn_prompt is None:
            turn_prompt = await self.prompt_source.for_turn(prompt, history, audio_emotion=audio_emotion)
        for stage, seconds in turn_prompt.timings.items():
            trace.busy(stage, seconds)
        if turn_prompt.trace:
            trace.busy("prompt", now() - t0_prompt)
            trace.text["prompt_context"] = turn_prompt.trace

        sent_any = False
        part_id = 0
        async for kind, payload in _answer_events(engine.agent, prompt, history, turn_prompt.system,
                                                  trace, tool_log, should_stop, splitter):
            if should_stop():
                return
            if kind == "tool_started":
                if engine.filler is None or sent_any:
                    continue
                frames = await engine.filler.frames()
                if not frames:
                    continue
                sent_any = True
                part_id += 1
                for frame in frames:
                    if should_stop():
                        return
                    yield ReplyAudio(pcm=frame, part=engine.filler.text, part_id=part_id, filler=True)
                continue
            sentence = payload
            sent_any = True
            t0 = now()                   # 这一句开始合成
            first_frame = True
            part_id += 1
            async for frame in engine.tts.synthesize(sentence, speed=turn_prompt.speech.speed,
                                                     should_stop=should_stop):
                if should_stop():
                    return               # 合成期间被打断：这一句剩下的音频丢掉
                if first_frame:
                    trace.mark(TraceEvent.TTS_FIRST_AUDIO)
                    # 每句的纯合成耗时（不含 LLM），单位 ms
                    trace.text.setdefault("tts_synth_ms", []).append(round((now() - t0) * 1000, 1))
                    first_frame = False
                yield ReplyAudio(pcm=frame, part=sentence, part_id=part_id)
        if should_stop():
            return
        trace.mark(TraceEvent.TTS_LAST_AUDIO)


async def _answer_events(agent: Agent, prompt: str, history: Sequence[Message], system_prompt: str,
                         trace: TurnTrace, tool_log: list[ToolRecord], should_stop: StopCheck,
                         splitter: SentenceSplitter):
    """把编排输出拆成句子和事件；工具调用的时间线、文本都记到 trace。"""
    items = agent.answer(prompt, history, system_prompt=system_prompt, should_stop=should_stop)
    async for item in items:
        if isinstance(item, Retrieved):
            trace.mark(TraceEvent.RETRIEVE)
            trace.text["retrieved"] = [{"id": hit.entry.id, "score": round(hit.score, 3)} for hit in item.hits]
            continue
        if isinstance(item, ToolCallStarted):
            yield "tool_started", None
            continue
        if isinstance(item, ToolCalled):
            trace.mark(TraceEvent.TOOL_CALL)
            continue
        if isinstance(item, ToolRecord):
            trace.mark(TraceEvent.TOOL_RESULT)
            trace.text.setdefault("tools", []).append(
                {"name": item.name, "arguments": item.arguments, "ms": round(item.ms * 1000, 1),
                 "rejected": item.rejected})
            tool_log.append(item)
            continue
        trace.mark(TraceEvent.LLM_FIRST_TOKEN)
        trace.text["reply_raw"] = trace.text.get("reply_raw", "") + item
        for sent in splitter.push(item):
            trace.mark(TraceEvent.SENTENCE_FIRST)
            trace.text.setdefault("sentences", []).append(sent)
            yield "sentence", sent
    for sent in splitter.flush():
        trace.mark(TraceEvent.SENTENCE_FIRST)
        trace.text.setdefault("sentences", []).append(sent)
        yield "sentence", sent
    trace.mark(TraceEvent.LLM_LAST_TOKEN)
    trace.mark(TraceEvent.SENTENCE_LAST)
