import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.metrics import (
    ResourceSample,
    ResourceSampler,
    ResourceSummary,
    TtsEvent,
    has_oom,
    parse_first_audio_ms,
    parse_gpu_line,
    parse_tts_events,
    summarize_turn,
)

LOG_LINES = [
    "12:00:00.000 🎉 首响时间 (First Audio Response): 800ms",
    "12:00:00.100 T2W(Python): wav_0.wav | 1.00s audio | 100.0ms inference | RTF=0.10 | t=800ms",
    "12:00:00.200 T2W(Python): wav_1.wav | 0.50s audio | 60.0ms inference | RTF=0.12 | t=1200ms",
    "12:00:00.300 T2W线程: wav_2.wav | 0.25s audio | 20.0ms inference | RTF=0.08 | t=1500ms | queue_wait=5.0ms",
]


def test_parse_first_audio_and_tts_events():
    assert parse_first_audio_ms(LOG_LINES) == 800
    events = parse_tts_events(LOG_LINES)
    assert [event.index for event in events] == [0, 1, 2]
    assert events[0] == TtsEvent(index=0, audio_sec=1.0, inference_ms=100.0, rtf=0.10, elapsed_ms=800)
    assert events[2].elapsed_ms == 1500


def test_summarize_turn_adds_speech_end_offset():
    events = parse_tts_events(LOG_LINES)
    timing = summarize_turn(events, speech_end_to_decode_ms=100.0)
    assert timing.first_audio_ms == pytest.approx(900.0)
    assert timing.last_audio_ms == pytest.approx(1600.0)
    assert timing.tts_audio_sec == pytest.approx(1.75)
    assert timing.tts_inference_ms == pytest.approx(180.0)
    assert timing.tts_chunks == 3
    assert timing.tts_rtf_max == pytest.approx(0.12)
    assert timing.tts_rtf_mean == pytest.approx(180.0 / 1750.0)


def test_summarize_turn_without_tts():
    timing = summarize_turn([], speech_end_to_decode_ms=50.0)
    assert timing.first_audio_ms is None
    assert timing.last_audio_ms is None
    assert timing.tts_chunks == 0


def test_parse_gpu_line_and_oom_detection():
    assert parse_gpu_line("8123, 77\n") == (8123, 77)
    assert parse_gpu_line("") is None
    assert has_oom(["CUDA out of memory. Tried to allocate..."]) is True
    assert has_oom(["all good"]) is False


def test_resource_summary_ignores_missing_values():
    summary = ResourceSummary.from_samples(
        [
            ResourceSample(8000, 50, 100.0, 4096.0),
            ResourceSample(9000, 80, 200.0, 4096.0),
            ResourceSample(None, None, None, None),
        ]
    )
    assert summary.sample_count == 3
    assert summary.gpu_mem_peak_mib == 9000
    assert summary.gpu_mem_mean_mib == pytest.approx(8500.0)
    assert summary.gpu_util_peak_pct == 80
    assert summary.process_cpu_peak_pct == pytest.approx(200.0)
    assert summary.process_rss_peak_mib == pytest.approx(4096.0)


def test_resource_sampler_collects_samples():
    values = iter(range(1000))
    sampler = ResourceSampler(
        pid=None,
        interval=0.01,
        gpu_reader=lambda: (8000 + next(values), 50),
        process_reader=lambda _pid: None,
    )
    sampler.start()
    deadline = time.monotonic() + 2.0
    while sampler.sample_count < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    summary = sampler.stop()
    assert summary.sample_count >= 2
    assert summary.gpu_mem_peak_mib is not None
    assert summary.gpu_mem_peak_mib >= 8000


def test_process_tree_reader_reads_current_process():
    import os

    from w7lab.metrics import ProcessTreeReader

    reader = ProcessTreeReader()
    first = reader(os.getpid())
    assert first is not None and first[1] > 0
    time.sleep(0.01)
    second = reader(os.getpid())
    assert second is not None and second[0] >= 0
