import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.audio import write_audio
from w7lab.duplex import chunks_from_audio, chunks_from_case, classify_events


@dataclass
class _Event:
    content: str = ""
    is_listen: bool = False
    stop: bool = False


def test_chunks_from_audio_splits_and_appends_silence(tmp_path):
    source = tmp_path / "user.wav"
    t = np.arange(16000 * 2) / 16000
    write_audio(source, 0.1 * np.sin(2 * np.pi * 440 * t), 16000)

    chunks = chunks_from_audio(source, tmp_path / "chunks", silence_chunks=3)

    assert len(chunks) == 5  # 2s -> 2 片 + 3 片静音
    assert chunks[0].audio.name == "user_0000.wav"
    assert chunks[2].audio.name == "silence.wav"
    assert chunks[4].audio == chunks[2].audio


def test_chunks_from_case_pairs_audio_and_optional_image(tmp_path):
    for i in range(2):
        write_audio(tmp_path / f"case_{i:04d}.wav", np.zeros(1600), 16000)
    (tmp_path / "case_0001.jpg").write_bytes(b"jpg")

    chunks = chunks_from_case(str(tmp_path / "case_"), limit=5)

    assert len(chunks) == 2
    assert chunks[0].image is None
    assert chunks[1].image == tmp_path / "case_0001.jpg"
    with pytest.raises(FileNotFoundError):
        chunks_from_case(str(tmp_path / "missing_"), limit=1)


def test_classify_events_separates_speak_and_listen():
    speak, listen, text = classify_events(
        [_Event("你"), _Event("好", stop=True)]
    )
    assert (speak, listen, text) == (True, False, "你好")

    speak, listen, text = classify_events([_Event(is_listen=True)])
    assert (speak, listen, text) == (False, True, "")
