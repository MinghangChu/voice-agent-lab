"""全双工会话运行循环。

    AudioSource ──► [VadInputGate（仅路线 3）] ──► DuplexSession.feed()
    DuplexSession.events() ──► 轨迹 / 下行音频队列 ──► AudioSink

回合和打断全部由模型事件决定，不经过 dialog/session.py 的端点状态机。输入播完后继续
按实时速度送静音，等模型把最后一轮回复完；长时间没有事件时按空闲超时收尾。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable

from ..audio.format import FRAME_BYTES, FRAME_SEC, PLAY_FRAME_SEC, SAMPLE_WIDTH
from ..audio.sinks import AudioSink
from ..audio.sources import AudioSource, sleep_until
from ..core.config import SessionConfig
from ..core.tracing import TraceEvent, TurnTrace, now
from ..endpointing.input_gate import VadInputGate
from ..services.factory import DuplexServices
from .duplex import (
    AudioFrame,
    Decision,
    DuplexSessionError,
    ResponseDone,
    ResponseStarted,
    SessionError,
    SpeechStarted,
    SpeechStopped,
    StopRequested,
    TranscriptDelta,
)

SOURCE_EOF_GRACE_SEC = 1.0
DEFAULT_IDLE_TIMEOUT_SEC = 10.0


@dataclass
class _SpeechMark:
    start_t: float
    start_ms: int | None
    stop_t: float | None = None
    stop_ms: int | None = None
    item_id: str | None = None
    ignored_at: float | None = None


@dataclass(eq=False)
class _ResponseState:
    trace: TurnTrace
    response_id: str
    turn: int
    transcript: str = ""
    done_event: ResponseDone | None = None
    stop_event: StopRequested | None = None
    frames_produced: int = 0
    frames_played: int = 0
    emitted_samples: int = 0
    pending_audio: bytearray = field(default_factory=bytearray)
    audio_started: bool = False
    playing_notified: bool = False
    finalized: bool = False


@dataclass
class _PlayItem:
    kind: str                 # "frame" | "end"
    state: _ResponseState
    pcm: bytes = b""


async def run_duplex_session(
    source: AudioSource,
    sink: AudioSink,
    services: DuplexServices,
    config: SessionConfig,
    *,
    on_event: Callable[[str, TurnTrace | None], None] | None = None,
    idle_timeout_sec: float = DEFAULT_IDLE_TIMEOUT_SEC,
    source_eof_grace_sec: float = SOURCE_EOF_GRACE_SEC,
) -> list[TurnTrace]:
    """跑一次全双工会话，返回每条回复（或模型判定不回复的发言）一条时间线。"""
    if config.proactive.opener or config.proactive.backchannel:
        raise ValueError("全双工端到端路线不支持主动开场和附和（proactive.opener / proactive.backchannel）")

    session_started = now()
    sample_rate = services.engine.sample_rate
    frame_bytes = int(sample_rate * PLAY_FRAME_SEC) * SAMPLE_WIDTH
    samples_per_frame = frame_bytes // SAMPLE_WIDTH
    gate = VadInputGate(services.vad, config.guard) if services.vad is not None else None
    session = services.engine.open_session(config=config)

    records: list[TurnTrace] = []
    responses: dict[str, _ResponseState] = {}
    live_responses: set[_ResponseState] = set()
    current_state: _ResponseState | None = None
    pending_speech: _SpeechMark | None = None
    next_turn_id = 1
    source_done = False
    source_eof_at = 0.0
    saw_speech = False
    saw_response = False
    last_activity = now()
    error: BaseException | None = None
    done_event = asyncio.Event()
    playback_queue: asyncio.Queue[_PlayItem] = asyncio.Queue()
    player_task: asyncio.Task | None = None

    def emit(kind: str, trace: TurnTrace | None = None) -> None:
        if on_event is not None:
            on_event(kind, trace)

    def check_finish() -> None:
        if not source_done or pending_speech is not None or live_responses:
            return
        if not saw_speech and not saw_response and now() < source_eof_at + source_eof_grace_sec:
            return
        done_event.set()

    def new_speech_trace(speech: _SpeechMark | None, at: float) -> TurnTrace:
        nonlocal next_turn_id
        start = speech.start_t if speech is not None else at
        trace = TurnTrace(next_turn_id, session_start_sec=start - session_started)
        next_turn_id += 1
        trace.text["interrupted"] = False
        trace.text["reply_raw"] = ""
        trace.text["frames_produced"] = 0
        trace.text["frames_played"] = 0
        if speech is not None:
            trace.mark(TraceEvent.TURN_START, at=speech.start_t)
            trace.mark(TraceEvent.SPEECH_START, at=speech.start_t)
            if speech.start_ms is not None:
                trace.text["audio_start_ms"] = speech.start_ms
            if speech.stop_t is not None:
                trace.mark(TraceEvent.SPEECH_STOP, at=speech.stop_t)
                trace.mark(TraceEvent.UTTERANCE_READY, at=speech.stop_t)
                if speech.stop_ms is not None:
                    trace.text["audio_end_ms"] = speech.stop_ms
        else:
            trace.mark(TraceEvent.TURN_START, at=at)
        return trace

    def finish_unanswered(speech: _SpeechMark, at: float) -> None:
        nonlocal pending_speech
        trace = new_speech_trace(speech, at)
        trace.text["no_reply"] = True
        trace.text["note"] = "模型未回复"
        trace.mark(TraceEvent.TURN_END, at=at)
        records.append(trace)
        if pending_speech is speech:
            pending_speech = None
        emit("no_reply", trace)
        check_finish()

    def finalize(state: _ResponseState) -> None:
        if state.finalized:
            return
        state.finalized = True
        trace = state.trace
        trace.text["frames_produced"] = state.frames_produced
        trace.text["frames_played"] = state.frames_played
        trace.text["reply_raw"] = state.transcript
        if state.done_event is not None:
            trace.text["response_status"] = state.done_event.status
            if state.done_event.reason is not None:
                trace.text["response_reason"] = state.done_event.reason
            if state.done_event.played_samples is not None:
                trace.text["played_samples"] = state.done_event.played_samples
        if state.stop_event is not None:
            trace.text["stop_reason"] = state.stop_event.reason
            trace.text["played_samples"] = (
                state.stop_event.played_samples if state.stop_event.played_samples is not None
                else state.frames_played * samples_per_frame)
            trace.text["emitted_samples"] = (
                state.stop_event.emitted_samples if state.stop_event.emitted_samples is not None
                else state.emitted_samples)
        records.append(trace)
        live_responses.discard(state)
        if state.done_event is not None and state.done_event.status == "completed":
            emit("play_done", trace)
        check_finish()

    async def player_loop() -> None:
        nonlocal last_activity
        while True:
            item = await playback_queue.get()
            if item.kind == "frame":
                state = item.state
                if not state.playing_notified:
                    state.playing_notified = True
                    await sink.begin(state.trace.turn_id)
                    if gate is not None:
                        gate.notify_playback(True)
                state.frames_played += 1
                await sink.write(item.pcm)
                last_activity = now()
            else:
                if gate is not None:
                    gate.notify_playback(False)
                finalize(item.state)

    def start_player() -> None:
        nonlocal player_task
        player_task = asyncio.create_task(player_loop())

    async def stop_player_and_clear() -> int:
        nonlocal player_task
        task = player_task
        player_task = None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        dropped = 0
        while not playback_queue.empty():
            item = playback_queue.get_nowait()
            if item.kind == "frame":
                dropped += 1
            elif item.kind == "end":
                finalize(item.state)
        if gate is not None:
            gate.notify_playback(False)
        start_player()
        return dropped

    def state_for(response_id: str | None) -> _ResponseState | None:
        if response_id:
            state = responses.get(response_id)
            if state is not None:
                return state
        current = current_state
        if current is not None and not current.finalized and (
                response_id is None or current.response_id == response_id):
            return current
        return None

    async def handle_event(event) -> None:
        nonlocal pending_speech, current_state, next_turn_id
        nonlocal saw_speech, saw_response, last_activity
        last_activity = now()

        if isinstance(event, SpeechStarted):
            if pending_speech is not None and pending_speech.stop_t is None:
                return
            if pending_speech is not None and pending_speech.stop_t is not None:
                # 模型还没决定回复前，同一段话被输入检测拆成多段：合并成一次用户发言
                pending_speech.stop_t = None
                pending_speech.stop_ms = None
                pending_speech.ignored_at = None
                return
            saw_speech = True
            pending_speech = _SpeechMark(start_t=now(), start_ms=event.audio_start_ms,
                                         item_id=event.item_id)
            trace = current_state.trace if current_state is not None and not current_state.finalized else None
            emit("speech_start", trace)
            return

        if isinstance(event, SpeechStopped):
            at = now()
            pending_ignored_at: float | None = None
            if pending_speech is not None and pending_speech.stop_t is None:
                pending_speech.stop_t = at
                pending_speech.stop_ms = event.audio_end_ms
                pending_ignored_at = pending_speech.ignored_at
            elif (current_state is not None and not current_state.finalized
                  and TraceEvent.SPEECH_START in current_state.trace.events
                  and TraceEvent.SPEECH_STOP not in current_state.trace.events):
                current_state.trace.mark(TraceEvent.SPEECH_STOP, at=at)
                current_state.trace.mark(TraceEvent.UTTERANCE_READY, at=at)
                if event.audio_end_ms is not None:
                    current_state.trace.text["audio_end_ms"] = event.audio_end_ms
            trace = current_state.trace if current_state is not None and not current_state.finalized else None
            emit("speech_stop", trace)
            if pending_ignored_at is not None and pending_speech is not None:
                finish_unanswered(pending_speech, max(at, pending_ignored_at))
            return

        if isinstance(event, Decision):
            if (event.action == "ignore" and not event.playback
                    and pending_speech is not None and pending_speech.stop_t is not None):
                finish_unanswered(pending_speech, now())
            elif (event.action == "ignore" and not event.playback
                  and pending_speech is not None and pending_speech.stop_t is None):
                pending_speech.ignored_at = now()
            return

        if isinstance(event, ResponseStarted):
            at = now()
            if (current_state is not None and not current_state.finalized
                    and current_state.done_event is None):
                raise DuplexSessionError("上一条回复尚未结束时开始了新回复")
            speech, pending_speech = pending_speech, None
            trace = new_speech_trace(speech, at)
            response_state = _ResponseState(
                trace=trace, response_id=event.response_id, turn=event.turn)
            responses[event.response_id] = response_state
            current_state = response_state
            live_responses.add(response_state)
            saw_response = True
            return

        if isinstance(event, TranscriptDelta):
            state = state_for(event.response_id)
            if state is None or state.finalized:
                return
            if event.text:
                state.transcript = event.text
            elif event.delta:
                state.transcript += event.delta
            state.trace.text["reply_raw"] = state.transcript
            return

        if isinstance(event, AudioFrame):
            state = state_for(event.response_id)
            if state is None or state.finalized:
                return
            at = now()
            if not state.audio_started:
                state.audio_started = True
                state.trace.mark(TraceEvent.ANSWER_FIRST, at=at)
                state.trace.mark(TraceEvent.PLAY_FIRST, at=at)
                state.trace.text["sample_start"] = event.sample_start
                emit("play_first", state.trace)
            state.trace.text["sample_end"] = event.sample_end
            state.emitted_samples = max(state.emitted_samples, event.sample_end)
            state.pending_audio.extend(event.pcm)
            while len(state.pending_audio) >= frame_bytes:
                frame = bytes(state.pending_audio[:frame_bytes])
                del state.pending_audio[:frame_bytes]
                state.frames_produced += 1
                playback_queue.put_nowait(_PlayItem("frame", state, frame))
            return

        if isinstance(event, ResponseDone):
            state = state_for(event.response_id)
            if state is None:
                raise DuplexSessionError(f"收到未知回复的 response.done：{event.response_id!r}")
            if state.finalized:
                return
            at = now()
            if event.transcript:
                state.transcript = event.transcript
                state.trace.text["reply_raw"] = state.transcript
            state.done_event = event
            state.trace.text["response_status"] = event.status
            if event.reason is not None:
                state.trace.text["response_reason"] = event.reason
            if event.played_samples is not None:
                state.trace.text["played_samples"] = event.played_samples
            if event.status == "completed":
                if state.pending_audio:
                    remaining = bytes(state.pending_audio)
                    state.pending_audio.clear()
                    state.frames_produced += 1
                    playback_queue.put_nowait(
                        _PlayItem("frame", state, remaining + bytes(frame_bytes - len(remaining))))
                state.trace.mark(TraceEvent.PLAY_LAST, at=at)
                state.trace.mark(TraceEvent.TURN_END, at=at)
                playback_queue.put_nowait(_PlayItem("end", state))
            else:
                state.trace.mark(TraceEvent.TURN_END, at=at)
                if state.stop_event is None:
                    dropped = await stop_player_and_clear()
                    state.trace.mark(TraceEvent.QUEUE_CLEARED, at=at)
                    state.trace.counts[TraceEvent.QUEUE_CLEARED] = dropped
                finalize(state)
                if current_state is state:
                    current_state = None
            return

        if isinstance(event, StopRequested):
            state = state_for(event.response_id)
            if state is None:
                raise DuplexSessionError(f"收到未知回复的停播请求：{event.response_id!r}")
            if state.finalized or state.stop_event is not None:
                return
            at = now()
            trace = state.trace
            trace.text["interrupted"] = True
            trace.mark(TraceEvent.BARGE_IN, at=at)
            trace.mark(TraceEvent.PLAY_STOP, at=at)
            state.stop_event = event
            dropped = await stop_player_and_clear()
            trace.mark(TraceEvent.QUEUE_CLEARED, at=at)
            trace.counts[TraceEvent.QUEUE_CLEARED] = dropped
            trace.text["interrupt"] = {
                "stop_ms": 0.0,
                "played_sec": round(state.frames_played * PLAY_FRAME_SEC, 2),
                "dropped_frames": dropped,
                "dropped_sec": round(dropped * PLAY_FRAME_SEC, 2),
                "llm_pending": False,
                "tts_pending": False,
            }
            local_samples = state.frames_played * samples_per_frame
            trace.text["played_samples"] = (
                event.played_samples if event.played_samples is not None else local_samples)
            trace.text["emitted_samples"] = (
                event.emitted_samples if event.emitted_samples is not None else state.emitted_samples)
            trace.text["stop_reason"] = event.reason
            await session.confirm_playback(local_samples)
            trace.text["interrupt"]["stop_ms"] = round((now() - at) * 1000, 1)
            emit("barge_in", trace)
            return

        if isinstance(event, SessionError):
            message = event.message if event.code is None else f"{event.message} ({event.code})"
            raise DuplexSessionError(message)

        raise DuplexSessionError(f"未知的全双工事件：{event!r}")

    async def feed_task() -> None:
        nonlocal source_done, source_eof_at, last_activity, error
        try:
            async for frame in source.frames():
                outputs = gate.process(frame) if gate is not None else [frame]
                for output in outputs:
                    await session.feed(output)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 交给主循环统一清理后抛出
            error = exc
            done_event.set()
            return
        source_done = True
        source_eof_at = now()
        last_activity = now()
        check_finish()
        silence = bytes(FRAME_BYTES)
        next_t = now()
        while not done_event.is_set():
            next_t += FRAME_SEC
            await sleep_until(next_t)
            if done_event.is_set():
                break
            if now() - last_activity >= idle_timeout_sec:
                if live_responses:
                    error = DuplexSessionError(f"等待模型事件超时（{idle_timeout_sec:g}s）")
                done_event.set()
                break
            outputs = gate.process(silence) if gate is not None else [silence]
            for output in outputs:
                await session.feed(output)
            check_finish()

    async def events_task() -> None:
        nonlocal error
        try:
            async for event in session.events():
                await handle_event(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 交给主循环统一清理后抛出
            error = exc
            done_event.set()
        else:
            if not done_event.is_set():
                error = DuplexSessionError("服务端事件流已结束")
                done_event.set()

    await session.open()
    start_player()
    feeder = asyncio.create_task(feed_task())
    consumer = asyncio.create_task(events_task())
    try:
        await done_event.wait()
    finally:
        for task in (feeder, consumer):
            task.cancel()
        await asyncio.gather(feeder, consumer, return_exceptions=True)
        if player_task is not None:
            player_task.cancel()
            await asyncio.gather(player_task, return_exceptions=True)
        await session.close()
        await sink.close()
    if error is not None:
        raise error
    if pending_speech is not None:
        finish_unanswered(pending_speech, now())
    records.sort(key=lambda trace: trace.turn_id)
    return records
