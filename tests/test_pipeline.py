"""用假服务测管道本身：两个队列、四个 worker、埋点。不需要任何模型。"""

import asyncio
import wave

import numpy as np
import pytest

from rawpipe.audio import FRAME_BYTES, SAMPLE_RATE
from rawpipe.llm import FakeLLM
from rawpipe.pipeline import run_turn
from rawpipe.sinks import FileSink
from rawpipe.sources import FileSource
from rawpipe.stt import FakeSTT
from rawpipe.tracing import format_table, segment_ms
from rawpipe.tts import FakeTTS


def write_wav(path, seconds: float = 1.0) -> None:
    w = wave.open(str(path), "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SAMPLE_RATE)
    w.writeframes(np.random.default_rng(0).integers(-500, 500, int(seconds * SAMPLE_RATE)).astype(np.int16).tobytes())
    w.close()


def fakes():
    return FakeSTT(text="你好，请介绍一下你自己。"), FakeLLM(), FakeTTS()


def test_two_turns_have_a_complete_ordered_timeline(tmp_path):
    write_wav(tmp_path / "q.wav", seconds=1.0)
    stt, llm, tts = fakes()
    order = ["turn_start", "frame_first", "frame_last", "up_eof", "asr_final", "llm_first_token",
             "sentence_first", "tts_first_audio", "play_first", "llm_last_token", "tts_last_audio",
             "play_last", "turn_end"]
    for i in (1, 2):
        trace = asyncio.run(run_turn(
            i, FileSource(tmp_path / "q.wav", realtime=False), stt, llm, tts,
            FileSink(tmp_path / f"r{i}.wav", tts.sample_rate, realtime=False)))
        ev = trace.events
        assert all(name in ev for name in order), sorted(set(order) - set(ev))
        stamps = [ev[name] for name in order]
        assert stamps == sorted(stamps)
        assert trace.text["asr_text"] == "你好，请介绍一下你自己。"
        assert trace.text["partial_first"]
        # 1 秒音频 = 16000 个采样点，每帧 512 点 → 32 帧（最后一帧不足）
        assert trace.counts["frame_first"] == 32
        assert trace.to_dict()["queue_wait_ms"]["up"]["n"] == 33     # 32 帧 + 1 个结束标记
        assert trace.to_dict()["queue_wait_ms"]["down"]["n"] > 0
    assert len(llm.history) == 2                                  # 多轮历史被保留
    with wave.open(str(tmp_path / "r1.wav")) as w:               # 回复确实存成了音频
        assert w.getnframes() > 0 and w.getframerate() == tts.sample_rate


def test_empty_transcript_skips_reply(tmp_path):
    write_wav(tmp_path / "q.wav", seconds=0.2)
    llm = FakeLLM()
    trace = asyncio.run(run_turn(1, FileSource(tmp_path / "q.wav", realtime=False),
                                 FakeSTT(text="   "), llm, FakeTTS(),
                                 FileSink(tmp_path / "r.wav", SAMPLE_RATE, realtime=False)))
    assert "llm_first_token" not in trace.events
    assert "play_last" in trace.events                             # 播放 worker 仍然正常收尾
    assert llm.history == [] and trace.text["note"]


def test_source_crash_does_not_hang(tmp_path):
    class BrokenSource:
        async def frames(self):
            yield bytes(FRAME_BYTES)
            raise RuntimeError("mic lost")

    stt, llm, tts = fakes()
    with pytest.raises(RuntimeError, match="mic lost"):
        asyncio.run(asyncio.wait_for(run_turn(1, BrokenSource(), stt, llm, tts,
                                              FileSink(tmp_path / "r.wav", SAMPLE_RATE, realtime=False)), 5))


def test_sink_crash_surfaces(tmp_path):
    write_wav(tmp_path / "q.wav", seconds=0.2)
    stt, llm, tts = fakes()

    class BrokenSink:
        sample_rate = SAMPLE_RATE

        async def write(self, pcm):
            raise RuntimeError("speaker gone")

        async def close(self):
            pass

    with pytest.raises(RuntimeError, match="speaker gone"):
        asyncio.run(asyncio.wait_for(run_turn(1, FileSource(tmp_path / "q.wav", realtime=False),
                                              stt, llm, tts, BrokenSink()), 5))


def test_table_renders_every_column(tmp_path):
    write_wav(tmp_path / "q.wav", seconds=0.3)
    stt, llm, tts = fakes()
    trace = asyncio.run(run_turn(1, FileSource(tmp_path / "q.wav", realtime=False), stt, llm, tts,
                                 FileSink(tmp_path / "r.wav", SAMPLE_RATE, realtime=False)))
    d = trace.to_dict()
    for start, end in [("frame_first", "asr_partial_first"), ("frame_last", "asr_final"),
                       ("asr_final", "llm_first_token"), ("sentence_first", "tts_first_audio"),
                       ("frame_last", "play_first"), ("frame_last", "play_last")]:
        assert segment_ms(d, start, end) >= 0
    lines = format_table([d]).splitlines()
    assert len(lines) == 3                                        # 表头 + 一轮 + 均值
    for name in ("ASR首字", "ASR最终", "LLM首token", "TTS首包", "端到端", "全程"):
        assert name in lines[0]
    assert lines[1].count("-") == 0                               # 这一轮每一列都有数字
