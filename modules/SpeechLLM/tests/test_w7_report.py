import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.demo import TurnResult
from w7lab.metrics import ResourceSummary, TurnTiming
from w7lab.report import write_results


def _turn(index=0, first=900.0, last=1600.0) -> TurnResult:
    return TurnResult(
        index=index,
        user_audio=Path(f"/tmp/w7/turn_{index}/user.wav"),
        user_text="你好",
        assistant_audio=Path(f"/tmp/w7/turn_{index}/assistant.wav"),
        assistant_text="您好，有什么可以帮您？",
        round_dir=Path(f"/tmp/w7/round_{index:03d}"),
        timing=TurnTiming(
            speech_end_to_decode_ms=100.0,
            first_audio_ms=first,
            last_audio_ms=last,
            tts_audio_sec=1.75,
            tts_inference_ms=180.0,
            tts_rtf_mean=0.103,
            tts_rtf_max=0.12,
            tts_chunks=3,
        ),
        prefill_ms=(21.0, 22.0, 23.0),
        decode_sec=2.5,
    )


def test_write_results_creates_latency_resources_summary(tmp_path):
    resources = ResourceSummary(
        sample_count=10,
        gpu_mem_peak_mib=9000,
        gpu_mem_mean_mib=8500.0,
        gpu_util_peak_pct=80,
        gpu_util_mean_pct=50.0,
        process_cpu_peak_pct=200.0,
        process_cpu_mean_pct=150.0,
        process_rss_peak_mib=4096.0,
    )
    paths = write_results(
        tmp_path,
        [_turn(0), _turn(1, first=950.0, last=1700.0)],
        resources,
        meta={"model": "MiniCPM-o 4.5 Q4_K_M", "config": {"media_type": 1}},
    )

    rows = [json.loads(line) for line in paths["latency"].read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["turn"] == 1
    assert rows[0]["first_audio_ms"] == 900.0
    assert rows[0]["prefill_ms"] == [21.0, 22.0, 23.0]
    assert rows[1]["turn"] == 2

    with open(paths["resources"], encoding="utf-8") as handle:
        resource_rows = list(csv.DictReader(handle))
    assert resource_rows[0]["gpu_mem_peak_mib"] == "9000"
    assert resource_rows[0]["sample_count"] == "10"

    summary = paths["summary"].read_text(encoding="utf-8")
    assert "MiniCPM-o 4.5 Q4_K_M" in summary
    assert "900" in summary
    assert "9000" in summary

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    assert meta["model"] == "MiniCPM-o 4.5 Q4_K_M"
    assert meta["summary"]["turn_count"] == 2
    assert meta["summary"]["first_audio_ms_min"] == 900.0


def test_regenerate_rebuilds_summary_offline(tmp_path):
    from w7lab.report import regenerate

    resources = ResourceSummary(
        sample_count=5,
        gpu_mem_peak_mib=9000,
        gpu_mem_mean_mib=8500.0,
        gpu_util_peak_pct=80,
        gpu_util_mean_pct=50.0,
        process_cpu_peak_pct=200.0,
        process_cpu_mean_pct=150.0,
        process_rss_peak_mib=4096.0,
    )
    write_results(tmp_path, [_turn(0)], resources, meta={"model": "demo"})
    (tmp_path / "summary.md").write_text("stale", encoding="utf-8")

    paths = regenerate(tmp_path)
    assert "demo" in paths["summary"].read_text(encoding="utf-8")
    assert "stale" not in paths["summary"].read_text(encoding="utf-8")


def test_write_duplex_result_contains_resources_and_speak_text(tmp_path):
    from w7lab.duplex import DuplexChunkResult
    from w7lab.report import write_duplex_result

    resources = ResourceSummary(
        sample_count=3,
        gpu_mem_peak_mib=10461,
        gpu_mem_mean_mib=9000.0,
        gpu_util_peak_pct=91,
        gpu_util_mean_pct=40.0,
        process_cpu_peak_pct=325.0,
        process_cpu_mean_pct=120.0,
        process_rss_peak_mib=7247.0,
    )
    chunks = [
        DuplexChunkResult(1, True, False, "你好", 0.2),
        DuplexChunkResult(2, False, True, "", 0.1),
    ]
    paths = write_duplex_result(
        tmp_path,
        chunks,
        resources,
        meta={"session": {"media_type": 2}},
        tts_wavs=[Path("/tmp/wav_0.wav")],
    )
    data = json.loads(paths["duplex"].read_text(encoding="utf-8"))
    assert data["resources"]["gpu_mem_peak_mib"] == 10461
    assert len(data["chunks"]) == 2
    assert data["tts_wavs"] == ["/tmp/wav_0.wav"]
    summary = paths["summary"].read_text(encoding="utf-8")
    assert "你好" in summary
    assert "10461" in summary
