import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.audio import (
    AudioError,
    audio_duration_sec,
    concat_audio_files,
    read_tts_wavs,
    split_wav_16k,
    tts_wav_files,
    write_audio,
)


def _tone(seconds: float, rate: int, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return 0.2 * np.sin(2 * np.pi * freq * t)


def test_split_wav_pads_last_chunk(tmp_path):
    source = tmp_path / "user.wav"
    write_audio(source, _tone(2.5, 16000), 16000)

    chunks = split_wav_16k(source, tmp_path / "chunks")

    assert [path.name for path in chunks] == [
        "chunk_0000.wav",
        "chunk_0001.wav",
        "chunk_0002.wav",
    ]
    for path in chunks:
        data, rate = sf.read(path, dtype="int16")
        assert rate == 16000
        assert data.shape == (16000,)


def test_split_wav_preserves_prefix_and_empty_audio_errors(tmp_path):
    source = tmp_path / "user.wav"
    write_audio(source, _tone(0.2, 16000), 16000)
    chunks = split_wav_16k(source, tmp_path / "chunks", prefix="turn01")
    assert chunks[0].name == "turn01_0000.wav"

    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros(0, dtype=np.float32), 16000)
    with pytest.raises(AudioError):
        split_wav_16k(empty, tmp_path / "empty-chunks")


def test_tts_wav_files_are_sorted_numerically(tmp_path):
    round_dir = tmp_path / "round_000"
    wav_dir = round_dir / "tts_wav"
    wav_dir.mkdir(parents=True)
    for index, seconds in ((10, 0.1), (2, 0.2), (0, 0.3)):
        write_audio(wav_dir / f"wav_{index}.wav", _tone(seconds, 24000), 24000)

    files = tts_wav_files(round_dir)
    assert [path.name for path in files] == ["wav_0.wav", "wav_2.wav", "wav_10.wav"]

    data, rate = read_tts_wavs(round_dir)
    assert rate == 24000
    assert data.shape[0] == int((0.3 + 0.2 + 0.1) * 24000)


def test_read_tts_wavs_requires_audio(tmp_path):
    with pytest.raises(AudioError):
        read_tts_wavs(tmp_path / "round_000")


def test_concat_audio_files_resamples_to_common_rate(tmp_path):
    first = tmp_path / "user.wav"
    second = tmp_path / "assistant.wav"
    write_audio(first, _tone(0.5, 16000), 16000)
    write_audio(second, _tone(0.5, 24000), 24000)
    output = tmp_path / "dialogue.wav"

    concat_audio_files([first, second], output, sample_rate=24000)

    data, rate = sf.read(output)
    assert rate == 24000
    assert audio_duration_sec(output) == pytest.approx(1.0, abs=0.02)
