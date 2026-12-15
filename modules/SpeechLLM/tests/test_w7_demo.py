import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.audio import write_audio
from w7lab.demo import (
    DemoError,
    TurnInput,
    run_dialogue,
    wait_for_tts_complete,
    write_dialogue,
)


def _tone(seconds: float, rate: int) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return 0.1 * np.sin(2 * np.pi * 440.0 * t)


class _FakeClient:
    def __init__(self, output_dir: Path, log_path: Path):
        self.output_dir = output_dir
        self.log_path = log_path
        self.prefill_calls = []

    def prefill(self, audio_path, *, cnt, **_kwargs):
        self.prefill_calls.append((Path(audio_path), cnt))
        return {"success": True}

    def decode(self, *, round_idx, **_kwargs):
        wav_dir = self.output_dir / f"round_{round_idx:03d}" / "tts_wav"
        wav_dir.mkdir(parents=True, exist_ok=True)
        write_audio(wav_dir / f"wav_{round_idx * 1000}.wav", _tone(0.4, 24000), 24000)
        write_audio(wav_dir / f"wav_{round_idx * 1000 + 1}.wav", _tone(0.3, 24000), 24000)
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(
                f"12:00:00.000 T2W(Python): wav_{round_idx * 1000}.wav | "
                "0.40s audio | 40.0ms inference | RTF=0.10 | t=500ms\n"
            )
            log.write(
                f"12:00:00.100 T2W(Python): wav_{round_idx * 1000 + 1}.wav | "
                "0.30s audio | 30.0ms inference | RTF=0.10 | t=800ms\n"
            )
        yield type("Event", (), {"content": "你", "stop": False})()
        yield type("Event", (), {"content": "好", "stop": True})()


def test_wait_for_tts_complete_detects_quiet_period(tmp_path):
    round_dir = tmp_path / "round_000"
    wav_dir = round_dir / "tts_wav"
    wav_dir.mkdir(parents=True)

    def writer():
        time.sleep(0.05)
        write_audio(wav_dir / "wav_0.wav", _tone(0.1, 24000), 24000)
        time.sleep(0.05)
        write_audio(wav_dir / "wav_1.wav", _tone(0.1, 24000), 24000)

    import threading

    thread = threading.Thread(target=writer)
    thread.start()
    files = wait_for_tts_complete(round_dir, quiet_sec=0.1, timeout=2)
    thread.join()
    assert [path.name for path in files] == ["wav_0.wav", "wav_1.wav"]


def test_run_dialogue_measures_turn_and_collects_text(tmp_path):
    user_audio = tmp_path / "user.wav"
    write_audio(user_audio, _tone(2.2, 16000), 16000)
    output_dir = tmp_path / "server-out"
    output_dir.mkdir()
    log_path = tmp_path / "server.log"
    log_path.write_text("", encoding="utf-8")
    client = _FakeClient(output_dir, log_path)

    turns = run_dialogue(
        client,
        [TurnInput(audio=user_audio, text="你好")],
        output_dir,
        log_path,
        quiet_sec=0.05,
        tts_timeout=2,
    )

    assert len(turns) == 1
    turn = turns[0]
    assert turn.assistant_text == "你好"
    assert turn.assistant_audio is not None and turn.assistant_audio.is_file()
    assert turn.timing.tts_chunks == 2
    assert turn.timing.first_audio_ms is not None and turn.timing.first_audio_ms >= 500
    assert turn.timing.tts_audio_sec == pytest.approx(0.7)
    assert len(turn.prefill_ms) == 3  # 2.2s -> 3 个 1s 片段
    assert [cnt for _, cnt in client.prefill_calls] == [1, 2, 3]


def test_run_dialogue_without_tts_raises(tmp_path):
    user_audio = tmp_path / "user.wav"
    write_audio(user_audio, _tone(0.5, 16000), 16000)
    output_dir = tmp_path / "server-out"
    output_dir.mkdir()
    log_path = tmp_path / "server.log"
    log_path.write_text("", encoding="utf-8")

    class NoTtsClient(_FakeClient):
        def decode(self, *, round_idx, **_kwargs):
            yield type("Event", (), {"content": "hi", "stop": True})()

    with pytest.raises(DemoError):
        run_dialogue(
            NoTtsClient(output_dir, log_path),
            [TurnInput(audio=user_audio, text="嗨")],
            output_dir,
            log_path,
            quiet_sec=0.05,
            tts_timeout=0.2,
        )


def test_write_dialogue_outputs_audio_and_markdown(tmp_path):
    user_audio = tmp_path / "user.wav"
    write_audio(user_audio, _tone(0.5, 16000), 16000)
    output_dir = tmp_path / "server-out"
    output_dir.mkdir()
    log_path = tmp_path / "server.log"
    log_path.write_text("", encoding="utf-8")
    turns = run_dialogue(
        _FakeClient(output_dir, log_path),
        [TurnInput(audio=user_audio, text="你好")],
        output_dir,
        log_path,
        quiet_sec=0.05,
        tts_timeout=2,
    )

    dialogue_dir = tmp_path / "dialogue"
    audio_path, text_path = write_dialogue(turns, dialogue_dir)

    assert audio_path.is_file()
    data, rate = sf.read(audio_path)
    assert rate == 24000
    assert data.shape[0] > 0
    markdown = text_path.read_text(encoding="utf-8")
    assert "你好" in markdown
    assert "first_audio_ms" in markdown
    assert "tts_rtf_mean: 0.100" in markdown


def test_wait_for_tts_complete_uses_generation_done_flag(tmp_path):
    round_dir = tmp_path / "round_000"
    wav_dir = round_dir / "tts_wav"
    wav_dir.mkdir(parents=True)
    write_audio(wav_dir / "wav_3.wav", _tone(0.1, 24000), 24000)
    (wav_dir / "generation_done.flag").write_text("3\n", encoding="utf-8")

    started = time.monotonic()
    files = wait_for_tts_complete(round_dir, quiet_sec=10.0, timeout=1.0)
    assert [path.name for path in files] == ["wav_3.wav"]
    assert time.monotonic() - started < 0.5
