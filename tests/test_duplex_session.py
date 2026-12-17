"""全双工会话运行循环：假全双工引擎驱动，不加载模型、不启动服务。"""

import asyncio

import numpy as np
import pytest

from rawpipe.audio.format import FRAME_BYTES, FRAME_SEC
from rawpipe.core.config import ProactiveSettings, SessionConfig
from rawpipe.dialog.duplex import SessionError
from rawpipe.dialog.duplex_session import DuplexSessionError, run_duplex_session
from rawpipe.services.edgein_engine import FakeDuplexEngine
from rawpipe.services.factory import DuplexServices

LOUD = (np.ones(FRAME_BYTES // 2, np.int16) * 3000).tobytes()
QUIET = bytes(FRAME_BYTES)
SAMPLES_PER_FRAME = 480                 # 20ms @ 24kHz


class Source:
    def __init__(self, gen):
        self._gen = gen

    def frames(self):
        return self._gen()


class TimedSource:
    def __init__(self, frames):
        self._frames = frames

    async def frames(self):
        for frame in self._frames:
            yield frame
            await asyncio.sleep(FRAME_SEC)


class RealtimeSink:
    sample_rate = 24000

    def __init__(self):
        self.frames: list[bytes] = []
        self.closed = False

    async def begin(self, turn_id: int) -> None:
        pass

    async def write(self, pcm: bytes) -> None:
        self.frames.append(pcm)
        await asyncio.sleep(len(pcm) / 2 / self.sample_rate)

    async def close(self) -> None:
        self.closed = True


class Hook:
    def __init__(self):
        self.events: list[str] = []

    def __call__(self, kind, trace) -> None:
        self.events.append(kind)

    async def wait(self, kind: str, n: int = 1) -> None:
        while self.events.count(kind) < n:
            await asyncio.sleep(0.005)


def run(source, sink, engine, hook=None, *, vad=None, timeout=10.0, idle_timeout_sec=10.0, **config_kw):
    services = DuplexServices(engine=engine, vad=vad)

    async def main():
        return await asyncio.wait_for(
            run_duplex_session(source, sink, services, SessionConfig(**config_kw),
                               on_event=hook, idle_timeout_sec=idle_timeout_sec),
            timeout)

    return asyncio.run(main())


def test_single_turn_trace_and_playback():
    hook = Hook()
    sink = RealtimeSink()
    engine = FakeDuplexEngine(reply="你好。", reply_sec=0.2)
    records = run(TimedSource([LOUD] * 4), sink, engine, hook)

    assert len(records) == 1
    d = records[0].to_dict()
    assert d["reply_raw"] == "你好。"
    assert d["interrupted"] is False
    for event in ("turn_start", "speech_start", "speech_stop", "utterance_ready",
                  "answer_first", "play_first", "play_last", "turn_end"):
        assert event in d["events_ms"], event
    assert "endpoint" not in d["events_ms"]
    assert "asr_text" not in d
    assert d["frames_produced"] == d["frames_played"] == 10
    assert d["sample_start"] == 0 and d["sample_end"] == 10 * SAMPLES_PER_FRAME
    assert d["audio_start_ms"] is not None and d["audio_end_ms"] is not None
    assert d["session_start_ms"] >= 0
    assert sink.closed and len(sink.frames) == 10
    assert len(engine.sessions) == 1
    assert hook.events.index("speech_start") < hook.events.index("play_first")
    assert hook.events.index("play_first") < hook.events.index("play_done")


def test_two_turns_share_one_duplex_session():
    hook = Hook()
    engine = FakeDuplexEngine(replies=["第一答。", "第二答。"], reply_sec=0.2)

    async def frames():
        for _ in range(4):
            yield LOUD
            await asyncio.sleep(FRAME_SEC)
        for _ in range(3):
            yield QUIET
            await asyncio.sleep(FRAME_SEC)
        await hook.wait("play_done", 1)
        for _ in range(4):
            yield LOUD
            await asyncio.sleep(FRAME_SEC)

    records = run(Source(frames), RealtimeSink(), engine, hook)
    assert [r.to_dict()["reply_raw"] for r in records] == ["第一答。", "第二答。"]
    first, second = (r.to_dict() for r in records)
    assert first["turn"] == 1 and second["turn"] == 2
    assert second["session_start_ms"] > first["session_start_ms"]
    assert len(engine.sessions) == 1
    assert hook.events.count("play_done") == 2


def test_stop_requested_clears_queue_and_new_reply_completes():
    hook = Hook()
    sink = RealtimeSink()
    engine = FakeDuplexEngine(replies=["第一答。", "第二答。"], reply_sec=0.6)

    async def frames():
        for _ in range(4):
            yield LOUD
            await asyncio.sleep(FRAME_SEC)
        for _ in range(3):
            yield QUIET
            await asyncio.sleep(FRAME_SEC)
        await hook.wait("play_first", 1)
        await asyncio.sleep(0.15)
        for _ in range(4):
            yield LOUD
            await asyncio.sleep(FRAME_SEC)
        for _ in range(3):
            yield QUIET
            await asyncio.sleep(FRAME_SEC)

    records = run(Source(frames), sink, engine, hook, idle_timeout_sec=3.0)
    assert len(records) == 2
    old, new = (r.to_dict() for r in records)
    assert old["interrupted"] is True
    for event in ("barge_in", "play_stop", "queue_cleared", "turn_end"):
        assert event in old["events_ms"], event
    assert "play_last" not in old["events_ms"]
    assert old["frames_produced"] == 30
    assert 0 < old["frames_played"] < old["frames_produced"]
    assert old["interrupt"]["dropped_frames"] > 0
    assert old["interrupt"]["played_sec"] > 0
    assert old["stop_reason"] == "yield"
    assert old["reply_raw"] == "第一答。"

    assert new["interrupted"] is False
    assert new["reply_raw"] == "第二答。"
    assert new["frames_produced"] == new["frames_played"] == 30
    assert "play_last" in new["events_ms"] and "barge_in" not in new["events_ms"]
    assert engine.sessions[0].confirmations == [old["frames_played"] * SAMPLES_PER_FRAME]


def test_route4_never_instantiates_input_gate(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("路线 4 不应构造 VadInputGate")

    monkeypatch.setattr("rawpipe.dialog.duplex_session.VadInputGate", forbidden)
    records = run(TimedSource([LOUD] * 4), RealtimeSink(), FakeDuplexEngine(reply="好。", reply_sec=0.1))
    assert len(records) == 1


def test_proactive_opener_is_rejected():
    config = ProactiveSettings(opener=True)
    services = DuplexServices(engine=FakeDuplexEngine(), vad=None)
    with pytest.raises(ValueError, match="不支持主动开场"):
        asyncio.run(run_duplex_session(
            TimedSource([LOUD] * 2), RealtimeSink(), services, SessionConfig(proactive=config)))


def test_source_eof_without_reply_ends_after_idle_timeout_with_no_reply_trace():
    hook = Hook()
    engine = FakeDuplexEngine(no_response=True)
    records = run(TimedSource([LOUD] * 4), RealtimeSink(), engine, hook, idle_timeout_sec=0.15)
    assert len(records) == 1
    d = records[0].to_dict()
    assert d["no_reply"] is True and d["reply_raw"] == ""
    assert d["frames_produced"] == d["frames_played"] == 0
    assert {"turn_start", "speech_start", "speech_stop", "utterance_ready", "turn_end"} <= set(d["events_ms"])
    assert "play_first" not in d["events_ms"]
    assert "no_reply" in hook.events


def test_decision_ignore_records_no_reply_turn_without_waiting_timeout():
    hook = Hook()
    engine = FakeDuplexEngine(ignore=True)
    records = run(TimedSource([LOUD] * 4), RealtimeSink(), engine, hook, idle_timeout_sec=5.0)
    assert len(records) == 1
    d = records[0].to_dict()
    assert d["no_reply"] is True and d["reply_raw"] == ""
    assert "turn_end" in d["events_ms"] and "answer_first" not in d["events_ms"]
    assert hook.events[-1] == "no_reply"


class _ErrorSession:
    def __init__(self):
        self.q = asyncio.Queue()
        self.closed = False

    async def open(self):
        pass

    async def feed(self, frame):
        self.q.put_nowait(SessionError(message="boom", code="server_error"))

    async def events(self):
        while True:
            item = await self.q.get()
            if item is None:
                return
            yield item

    async def confirm_playback(self, played_samples):
        pass

    async def close(self):
        self.closed = True
        self.q.put_nowait(None)


class _ErrorEngine:
    sample_rate = 24000
    supports_proactive = False

    def open_session(self, *, config):
        self.session = _ErrorSession()
        return self.session

    def close(self):
        pass


def test_session_error_is_raised_and_session_is_closed():
    engine = _ErrorEngine()
    with pytest.raises(DuplexSessionError, match="boom"):
        run(TimedSource([LOUD] * 4), RealtimeSink(), engine)
    assert engine.session.closed
