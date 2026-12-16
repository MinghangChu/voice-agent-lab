"""路线 2（单工端到端 + 外部端点）的会话测试：用假端到端引擎，不需要模型。"""

import asyncio
from collections import defaultdict

import numpy as np
import pytest

from rawpipe.audio.format import FRAME_BYTES
from rawpipe.core.config import EOTPolicy, ProactiveSettings, SessionConfig
from rawpipe.dialog.conversation import Conversation
from rawpipe.dialog.session import run_session
from rawpipe.endpointing.vad import FakeVAD
from rawpipe.services.factory import Services
from rawpipe.services.omni_engine import FakeOmniSimplexEngine

SEC = 0.032
REPLY = "你好，我在听。"


def frame(amp: int) -> bytes:
    return (amp * np.ones(FRAME_BYTES // 2, np.int16)).tobytes()


def nf(sec: float) -> int:
    return round(sec / SEC)


class Src:
    def __init__(self, gen):
        self._gen = gen

    def frames(self):
        return self._gen


class Hook:
    def __init__(self):
        self.counts: dict[str, int] = defaultdict(int)
        self.conds: dict[tuple[str, int], asyncio.Event] = defaultdict(asyncio.Event)
        self.traces: list = []

    def __call__(self, kind, trace):
        self.counts[kind] += 1
        self.conds[(kind, self.counts[kind])].set()
        if trace is not None:
            self.traces.append(trace)

    async def wait(self, kind: str, n: int = 1):
        await asyncio.wait_for(self.conds[(kind, n)].wait(), 5)


class GateSink:
    sample_rate = 24000

    def __init__(self, block_after: int | None = None):
        self.frames = 0
        self.block_after = block_after
        self.release = asyncio.Event()
        self.closed = False

    async def begin(self, turn_id: int) -> None:
        pass

    async def write(self, pcm: bytes) -> None:
        self.frames += 1
        if self.block_after is not None and self.frames >= self.block_after:
            await self.release.wait()

    async def close(self) -> None:
        self.closed = True


def go(source, segments, sink, hook=None, *, reply: str = REPLY, **config_kw):
    if not hasattr(source, "frames"):
        source = Src(source)
    engine = FakeOmniSimplexEngine(reply=reply)
    services = Services(vad=FakeVAD(segments), engine=engine)

    async def main():
        conversation = Conversation()
        config = SessionConfig(**{"min_silence_sec": 0.6, **config_kw})
        records = await asyncio.wait_for(
            run_session(source, sink, services, config, prompt_source=None,
                        conversation=conversation, on_event=hook), 10)
        return [r.to_dict() for r in records], conversation, engine

    return asyncio.run(main())


def test_single_turn_audio_goes_to_the_engine_and_reply_is_played():
    hook = Hook()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    sink = GateSink()
    records, conv, engine = go(frames(), [(0.0, 0.96)], sink, hook)

    assert len(records) == 1
    r = records[0]
    assert "asr_text" not in r and "endpoint" in r["events_ms"]
    assert "utterance_ready" in r["events_ms"] and "asr_final" not in r["events_ms"]
    assert r["reply_raw"] == REPLY
    assert "tts_first_audio" in r["events_ms"] and "answer_first" in r["events_ms"]
    assert r["frames_played"] > 0 and r["frames_produced"] == r["frames_played"]
    assert not r["interrupted"]
    assert engine.sessions and len(engine.sessions) == 1
    session = engine.sessions[0]
    assert len(session.utterances) == 1 and len(session.utterances[0]) > 0
    assert conv.messages[-1]["role"] == "assistant" and conv.messages[-1]["content"] == REPLY
    assert sink.closed


def test_two_turns_share_one_engine_session():
    hook = Hook()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_done", 1)
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    start2 = (nf(0.96) + nf(1.0)) * SEC
    records, _, engine = go(frames(), [(0.0, 0.96), (start2, start2 + 0.96)], GateSink(), hook)

    assert len(records) == 2
    assert all(r["reply_raw"] == REPLY for r in records)
    assert len(engine.sessions) == 1 and len(engine.sessions[0].utterances) == 2


def test_external_eot_model_cuts_a_short_pause():
    class FakeEOT:
        def prob_end_of_turn(self, pcm: bytes, lang: str) -> float:
            return 0.9

    hook = Hook()

    async def frames():
        for _ in range(nf(0.5)):
            yield frame(3000)
        for _ in range(nf(0.6)):
            yield frame(0)
        await hook.wait("play_done", 1)
        for _ in range(nf(0.5)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    start2 = 0.5 + 0.6
    engine = FakeOmniSimplexEngine(reply=REPLY)
    services = Services(vad=FakeVAD([(0.0, 0.5), (start2, start2 + 0.5)]), engine=engine, eot=FakeEOT())
    config = SessionConfig(min_silence_sec=2.0, eot_policy=EOTPolicy(pause_sec=0.2, recheck_sec=0.25, threshold=0.5))

    async def main():
        return await asyncio.wait_for(
            run_session(Src(frames()), GateSink(), services, config, prompt_source=None, on_event=hook), 10)

    records = asyncio.run(main())
    assert len(records) == 2
    assert all("eot_check" in r.events for r in records)


def test_barge_in_cancels_engine_and_next_turn_works():
    hook = Hook()
    sink = GateSink(block_after=1)

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)
        for _ in range(nf(0.64)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 2)
        sink.release.set()

    start2 = (nf(0.96) + nf(1.0)) * SEC
    records, _, engine = go(frames(), [(0.0, 0.96), (start2, start2 + 0.64)], sink, hook, reply="你好。我是助手。再见。")

    assert [r["interrupted"] for r in records] == [True, False]
    assert "barge_in" in records[0]["events_ms"]
    assert records[0]["interrupt"]["engine_stop_ms"] >= 0
    assert engine.sessions[0].cancelled >= 1
    assert records[1]["reply_raw"] == "你好。我是助手。再见。"
    assert "play_last" in records[1]["events_ms"]


def test_route2_rejects_proactive_opener():
    async def frames():
        yield frame(0)

    engine = FakeOmniSimplexEngine()
    services = Services(vad=FakeVAD([]), engine=engine)
    config = SessionConfig(proactive=ProactiveSettings(opener=True))
    with pytest.raises(ValueError, match="不支持主动开场"):
        asyncio.run(run_session(Src(frames()), GateSink(), services, config))
