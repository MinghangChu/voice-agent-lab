"""路线 2 的端到端引擎单元测试：假 OmniClient + 合成 WAV，不启动服务、不加载模型。"""

import asyncio
import threading
import time
from pathlib import Path

import numpy as np

from rawpipe.audio.format import FRAME_BYTES, iter_frames, read_wav_mono16, write_wav
from rawpipe.core.config import E2ESettings, SessionConfig
from rawpipe.dialog.conversation import Conversation
from rawpipe.services.omni_client import DecodeEvent
from rawpipe.services.omni_engine import (
    OMNI_SAMPLE_RATE,
    PREFILL_CHUNK_BYTES,
    OmniSimplexSession,
)


class FakeClient:
    def __init__(self):
        self.init_calls: list[dict] = []
        self.prefills: list[tuple[Path, int, bytes]] = []
        self.decoded_rounds: list[int] = []
        self.interrupted = 0
        self.interrupt_event = threading.Event()
        self.interrupt_waited = False
        self.round_dir: Path | None = None
        self.text = "你好呀。"
        self.wavs: list[bytes] = []

    def omni_init(self, **kwargs) -> dict:
        self.init_calls.append(kwargs)
        return {"success": True}

    def prefill(self, audio_path: Path, *, cnt: int) -> dict:
        pcm, rate = read_wav_mono16(audio_path)
        assert rate == 16000
        self.prefills.append((Path(audio_path), cnt, pcm))
        return {"success": True}

    def interrupt(self) -> dict:
        self.interrupted += 1
        self.interrupt_event.set()
        return {"success": True}

    def decode(self, *, round_idx: int | None = None):
        self.decoded_rounds.append(int(round_idx or 0))
        self.interrupt_event.clear()
        root = self.round_dir
        assert root is not None
        wav_dir = root / f"round_{round_idx:03d}" / "tts_wav"
        wav_dir.mkdir(parents=True, exist_ok=True)
        base = int(round_idx or 0) * 1000
        yield DecodeEvent(content=self.text[:2])
        for i, pcm in enumerate(self.wavs):
            path = wav_dir / f"wav_{base + i}.wav"
            write_wav(path, pcm, OMNI_SAMPLE_RATE)
            yield DecodeEvent(content=self.text[2:] if i == 0 else "")
            if self.interrupt_event.is_set():
                return
        (wav_dir / "generation_done.flag").write_text(str(base + max(len(self.wavs) - 1, 0)), encoding="utf-8")
        yield DecodeEvent(stop=True)


class ReusableSession(OmniSimplexSession):
    pass


def make_session(tmp_path, client: FakeClient, *, config: SessionConfig | None = None,
                 settings: E2ESettings | None = None) -> OmniSimplexSession:
    engine = _FakeEngine(tmp_path)
    session = OmniSimplexSession(engine, client, settings or E2ESettings(), config or SessionConfig(), tmp_path)
    return session


class _FakeEngine:
    def __init__(self, tmp_path: Path):
        self.ref_audio = tmp_path / "ref.wav"
        write_wav(self.ref_audio, bytes(32000), 16000)
        self.sample_rate = OMNI_SAMPLE_RATE


def test_open_initializes_context_with_reference_audio(tmp_path):
    client = FakeClient()
    session = make_session(tmp_path, client)

    async def main():
        await session.open()
        await session.close()

    asyncio.run(main())
    assert client.init_calls[0]["media_type"] == 1
    assert client.init_calls[0]["duplex_mode"] is False
    assert client.init_calls[0]["token2wav_device"] == "gpu:0"
    assert client.init_calls[0]["tts_gpu_layers"] == 100
    assert [(cnt, len(pcm)) for _, cnt, pcm in client.prefills] == [(0, 32000)]


def test_prefill_streams_full_chunks_and_flushes_trimmed_tail(tmp_path):
    client = FakeClient()
    session = make_session(tmp_path, client)
    # 2.5 秒语音：前 1 秒在说话过程中预填，剩下 1.5 秒判说完后补齐成两片（最后补零到 1 秒）
    speech = (np.ones(16000, dtype=np.int16) * 1000).tobytes()
    tail = (np.ones(8000, dtype=np.int16) * 2000).tobytes()
    pcm = speech * 2 + tail  # 40000 samples = 2.5s

    async def main():
        session.begin_utterance()
        for frame in iter_frames(pcm, FRAME_BYTES):
            await session.feed_utterance(frame)
        # 保留最后 1 秒：只有第 1 秒提交了
        await asyncio.sleep(0)
        utterance = await session.end_utterance(pcm)
        assert utterance.text is None and utterance.pcm == pcm
        await session.prepare_utterance(utterance, trace=_trace())
        return utterance

    asyncio.run(main())
    chunks = [(cnt, pcm_) for _, cnt, pcm_ in client.prefills]
    assert [cnt for cnt, _ in chunks] == [1, 2, 3]
    joined = b"".join(p for _, p in chunks)
    assert joined[:len(pcm)] == pcm
    assert len(joined) == 3 * PREFILL_CHUNK_BYTES
    assert all(len(p) == PREFILL_CHUNK_BYTES for _, p in chunks)


def _trace():
    from rawpipe.core.tracing import TraceEvent, TurnTrace
    tr = TurnTrace(1, session_start_sec=0.0)
    tr.events[TraceEvent.TURN_START] = 1.0
    return tr


def test_reply_streams_tts_wav_frames_and_trace(tmp_path):
    client = FakeClient()
    wav1 = (np.ones(1200, dtype=np.int16) * 111).tobytes()   # 50ms -> 3 帧（20ms/帧）
    wav2 = (np.ones(960, dtype=np.int16) * 222).tobytes()    # 40ms -> 2 帧
    client.wavs = [wav1, wav2]
    session = make_session(tmp_path, client)
    client.round_dir = session._session_dir
    trace = _trace()
    pcm = (np.ones(1600, dtype=np.int16) * 3000).tobytes()

    async def main():
        session.begin_utterance()
        await session.feed_utterance(pcm)
        utterance = await session.end_utterance(pcm)
        await session.prepare_utterance(utterance, trace=trace)
        frames = []
        async for chunk in session.reply(utterance, trace=trace, config=SessionConfig(),
                                         conversation=Conversation(), should_stop=lambda: False,
                                         tool_log=[]):
            frames.append(chunk)
        return frames

    frames = asyncio.run(main())
    got = b"".join(f.pcm for f in frames)
    assert got == wav1 + wav2
    assert [f.part_id for f in frames] == [1, 1, 1, 2, 2]
    assert trace.text["reply_raw"] == client.text
    assert "tts_first_audio" in trace.events and "tts_last_audio" in trace.events
    assert "llm_first_token" in trace.events and "llm_last_token" in trace.events
    assert client.decoded_rounds == [0]


def test_cancel_interrupts_server_and_waits_for_decode_to_stop(tmp_path):
    client = FakeClient()
    client.wavs = [(np.ones(24000 * 2, dtype=np.int16) * 111).tobytes()]

    class BlockingClient(FakeClient):
        def decode(self, *, round_idx: int | None = None):
            self.decoded_rounds.append(int(round_idx or 0))
            self.interrupt_event.clear()
            yield DecodeEvent(content="你好")
            while not self.interrupt_event.wait(0.01):
                time.sleep(0.01)
            yield DecodeEvent(stop=True)

    blocking = BlockingClient()
    session = make_session(tmp_path, blocking)
    blocking.round_dir = session._session_dir
    trace = _trace()
    pcm = (np.ones(1600, dtype=np.int16) * 3000).tobytes()

    async def main():
        session.begin_utterance()
        await session.feed_utterance(pcm)
        utterance = await session.end_utterance(pcm)
        await session.prepare_utterance(utterance, trace=trace)
        chunks = session.reply(utterance, trace=trace, config=SessionConfig(),
                               conversation=Conversation(), should_stop=lambda: False, tool_log=[])
        task = asyncio.create_task(anext(chunks))
        await asyncio.sleep(0.05)
        assert session.generating
        await session.cancel()
        assert blocking.interrupted == 1
        assert not session.generating and not session.synthesizing
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(main())
