"""陪伴会话：按用户加载人设和记忆，每轮生成提示词，会话结束后抽取记忆。"""

import asyncio
import re
from datetime import date
from typing import Any, Literal, Sequence

import numpy as np

from ..core.config import CompanionSettings
from ..core.tracing import now
from ..dialog.conversation import Conversation
from ..dialog.prompt import SpeechStyle, TurnPrompt
from ..services.embeddings import QUERY_PREFIX, TextEmbedder, normalized
from ..services.emotion import EmotionModel, EmotionResult
from ..services.llm import Message
from .emotion_fusion import fuse_emotions
from .empathy import select_strategy
from .extract import ExtractionError, Extractor
from .models import ExistingMemory, FinishReport, Memory, Persona, SessionInfo, UserRecord, UserSnapshot
from .persona import PersonaCatalog
from .prompt import OPENER_INSTRUCTION, build_prompt
from .store import MemoryStore, MemoryStoreError

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class CompanionError(ValueError):
    """用户 id 或人设不合法。"""


def emotion_summary(result: EmotionResult | None) -> dict[str, Any] | None:
    """trace 里的一路情绪原始结果；关闭时返回 None。"""
    if result is None:
        return None
    return {
        "label": result.label,
        "confidence": result.confidence,
        "secondary": list(result.secondary),
        "scores": result.scores,
    }


def render_transcript(conversation: Conversation) -> str:
    """把会话历史分开写成用户原话和助手原话；工具消息不写。

    分开是为了让抽取器只能从用户原话里取事实/偏好/事件，助手的话只用于判断承诺。
    """
    user_lines: list[str] = []
    assistant_lines: list[str] = []
    for turn in conversation.turns:
        for message in turn.messages:
            role = message.get("role")
            if role == "user":
                user_lines.append(f"用户：{message.get('content', '')}")
            elif role == "assistant" and message.get("content"):
                assistant_lines.append(f"助手：{message['content']}")
    parts = []
    if user_lines:
        parts.append("[用户原话]\n" + "\n".join(user_lines))
    if assistant_lines:
        parts.append("[助手原话；只用于判断承诺，不能作为用户事实、情绪或状态的依据]\n"
                     + "\n".join(assistant_lines))
    return "\n\n".join(parts)


class CompanionBackend:
    """进程级：持有记忆库、人设目录、编码器和抽取器。"""

    def __init__(self, settings: CompanionSettings, personas: PersonaCatalog, store: MemoryStore,
                 embedder: TextEmbedder, extractor: Extractor, emotion: EmotionModel | None = None):
        self._settings = settings
        self._personas = personas
        self._store = store
        self._embedder = embedder
        self._extractor = extractor
        self._emotion = emotion

    def open(self, user_id: str, persona_id: str | None = None) -> "Companion":
        if not USER_ID_PATTERN.fullmatch(user_id):
            raise CompanionError(f"用户 id 不合法：{user_id!r}（只允许字母、数字、_、.、-，最长 64）")
        user = self._store.get_user(user_id)
        if user is None:
            chosen = persona_id or self._settings.persona
            persona = self._personas.get(chosen)      # 先校验人设，不留下半个用户
            user = self._store.create_user(user_id, chosen)
        elif persona_id is not None and persona_id != user.persona_id:
            persona = self._personas.get(persona_id)
            user = self._store.set_persona(user_id, persona_id)
        else:
            persona = self._personas.get(user.persona_id)
        snapshot = self._store.load_snapshot(user)
        return Companion(self._settings, persona, user, snapshot, self._embedder, self._store,
                         self._extractor, self._emotion)

    def close(self) -> None:
        self._store.close()


class Companion:
    """一次会话的陪伴上下文；实现 PromptSource。"""

    def __init__(self, settings: CompanionSettings, persona: Persona, user: UserRecord,
                 snapshot: UserSnapshot, embedder: TextEmbedder, store: MemoryStore,
                 extractor: Extractor, emotion: EmotionModel | None = None):
        self._settings = settings
        self.persona = persona
        self.user = user
        self.snapshot = snapshot
        self._embedder = embedder
        self._store = store
        self._extractor = extractor
        self._emotion = emotion
        self._emotion_history: list[EmotionResult] = []

    async def for_turn(self, user_text: str, recent: Sequence[Message], *,
                       audio_emotion: EmotionResult | None = None) -> TurnPrompt:
        query = self._query(user_text, recent)

        async def encode_memory() -> tuple[np.ndarray, float]:
            started = now()
            vector = await asyncio.to_thread(self._encode_query, query)
            return vector, now() - started

        async def classify_emotion() -> tuple[EmotionResult | None, float]:
            if self._emotion is None:
                return None, 0.0
            started = now()
            result = await asyncio.to_thread(self._emotion.classify, user_text)
            return result, now() - started

        (vector, memory_ms), (text_emotion, emotion_ms) = await asyncio.gather(encode_memory(), classify_emotion())
        relevant = self._rank(vector)
        fused = fuse_emotions(
            text_emotion, audio_emotion,
            text_min_confidence=self._settings.emotion.min_confidence,
            audio_min_confidence=self._settings.speech_emotion.min_confidence,
            audio_margin=self._settings.speech_emotion.margin,
        )
        if fused.result is None:
            strategy_trace: dict[str, Any] = {"disabled": True}
            guidance = ""
            speech = SpeechStyle()
        else:
            emotion = fused.result
            threshold = (self._settings.speech_emotion.min_confidence
                         if fused.source == "audio" else self._settings.emotion.min_confidence)
            strategy = select_strategy(
                emotion, self._emotion_history, text=user_text,
                min_confidence=threshold,
                crisis_guard=self._settings.emotion.crisis_guard)
            self._emotion_history.append(emotion)
            self._emotion_history = self._emotion_history[-3:]
            strategy_trace = {
                "label": emotion.label,
                "confidence": emotion.confidence,
                "secondary": list(emotion.secondary),
                "scores": emotion.scores,
                "strategy": strategy.name,
                "risk": strategy.risk,
                "low_confidence": (emotion.label != "neutral" and emotion.confidence < threshold),
                "speed": strategy.speed,
                "source": fused.source,
                "text": emotion_summary(text_emotion),
                "audio": emotion_summary(audio_emotion),
            }
            guidance = strategy.guidance
            speech = SpeechStyle(speed=strategy.speed)
        built = build_prompt(self.persona, self.user, self.snapshot.pinned, self.snapshot.summary,
                             relevant, max_chars=self._settings.max_chars,
                             max_pinned=self._settings.max_pinned,
                             emotion=fused.result, emotion_guidance=guidance)
        scores = {memory.id: score for memory, score in relevant}
        trace = {
            "used": [{"id": memory.id, "kind": memory.kind,
                      "score": round(scores.get(memory.id, 0.0), 3),
                      "event_date": memory.event_date.isoformat() if memory.event_date is not None else None}
                     for memory in built.used],
            "pinned": len(self.snapshot.pinned),
            "summary": self.snapshot.summary.id if self.snapshot.summary is not None else None,
            "chars": built.chars,
            "emotion": strategy_trace,
        }
        timings = {"memory": memory_ms, "emotion": emotion_ms}
        return TurnPrompt(built.system, trace, timings, speech)

    async def opener(self, recent: Sequence[Message], *, today: date | None = None) -> TurnPrompt:
        """新会话开始时主动开场：优先跟进临近的事件或承诺，其次最近发生的，没有日期再按最近记忆。"""
        today = today or date.today()
        events = [memory for memory in self.snapshot.memories
                  if memory.kind in ("event", "commitment")]
        upcoming: list[tuple[int, Memory]] = []
        recent_past: list[tuple[int, Memory]] = []
        undated: list[Memory] = []
        for memory in events:
            if memory.event_date is None:
                undated.append(memory)
                continue
            delta = (memory.event_date - today).days
            if 0 <= delta <= 7:
                upcoming.append((delta, memory))
            elif -3 <= delta < 0:
                recent_past.append((-delta, memory))
        order = lambda pair: (pair[0], -pair[1].created_at.timestamp(), -pair[1].id)  # noqa: E731
        if upcoming:
            chosen = [memory for _, memory in sorted(upcoming, key=order)[:4]]
        elif recent_past:
            chosen = [memory for _, memory in sorted(recent_past, key=order)[:4]]
        else:
            chosen = list(reversed(undated[-4:]))
        relevant = tuple((memory, 1.0) for memory in chosen)
        built = build_prompt(self.persona, self.user, self.snapshot.pinned, self.snapshot.summary,
                             relevant, max_chars=self._settings.max_chars,
                             max_pinned=self._settings.max_pinned, today=today)
        scores = {memory.id: score for memory, score in relevant}
        trace = {
            "opener": True,
            "used": [{"id": memory.id, "kind": memory.kind,
                      "score": round(scores.get(memory.id, 0.0), 3),
                      "event_date": memory.event_date.isoformat() if memory.event_date is not None else None}
                     for memory in built.used],
            "pinned": len(self.snapshot.pinned),
            "summary": self.snapshot.summary.id if self.snapshot.summary is not None else None,
            "chars": built.chars,
        }
        return TurnPrompt(built.system + "\n\n" + OPENER_INSTRUCTION, trace)

    def _query(self, user_text: str, recent: Sequence[Message]) -> str:
        parts = [str(message.get("content", "")) for message in recent if message.get("role") == "user"][-2:]
        parts.append(user_text)
        return "；".join(part for part in parts if part)[-200:]

    def _encode_query(self, query: str) -> np.ndarray:
        return normalized(self._embedder.encode([QUERY_PREFIX + query]))[0]

    def _rank(self, vector: np.ndarray) -> list[tuple[Memory, float]]:
        if not self.snapshot.memories:
            return []
        scores = self.snapshot.vectors @ vector
        found: list[tuple[Memory, float]] = []
        for index, memory in enumerate(self.snapshot.memories):
            if memory.pinned or memory.kind == "summary":
                continue
            score = float(scores[index])
            if score >= self._settings.min_score:
                found.append((memory, score))
        found.sort(key=lambda pair: pair[1], reverse=True)
        return found[: self._settings.top_k]

    async def finish(self, conversation: Conversation, session: SessionInfo) -> FinishReport:
        started = now()

        def report(status: Literal["ok", "failed", "disabled"], memories: int = 0,
                   error: str | None = None) -> FinishReport:
            return FinishReport(status, memories, error, round((now() - started) * 1000, 1))

        try:
            self._store.begin_session(session)
        except MemoryStoreError as exc:
            return report("failed", error=str(exc))
        if not self._settings.extract:
            self._store.set_extract_status(session.session_id, "disabled")
            return report("disabled")
        transcript = render_transcript(conversation)
        if not transcript.strip():
            self._store.set_extract_status(session.session_id, "ok")
            return report("ok")
        try:
            existing = [ExistingMemory(memory.id, memory.kind, memory.text, memory.event_date)
                        for memory in self.snapshot.memories if memory.kind != "summary"][:30]
            extracted = await self._extractor.extract(transcript, session.ended_at.date(), existing)
            count = await asyncio.to_thread(self._store.add_memories, session, extracted)
        except (ExtractionError, MemoryStoreError) as exc:
            self._store.set_extract_status(session.session_id, "failed", str(exc))
            return report("failed", error=str(exc))
        self._store.set_extract_status(session.session_id, "ok")
        return report("ok", memories=count)
