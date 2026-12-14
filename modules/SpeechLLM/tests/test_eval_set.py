import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w5lab.eval_set import Clip, manifest_rows, select_evenly, validate_clips, write_manifest


def _clip(tmp_path: Path, clip_id="a", stratum="fleurs_zh_16k", text="你好"):
    path = tmp_path / f"{clip_id}.wav"
    sf.write(path, np.zeros(1600, dtype=np.float32), 16000)
    return Clip(id=clip_id, stratum=stratum, language="zh", path=path, text=text,
                sample_rate=16000, duration_s=0.1, source=f"test/{clip_id}.wav")


def test_select_evenly_is_deterministic_and_covers_ends():
    items = list(range(10))
    assert select_evenly(items, 3) == [0, 4, 9]
    assert select_evenly(items, 10) == items
    assert select_evenly(items, 20) == items
    with pytest.raises(ValueError):
        select_evenly(items, 0)


def test_manifest_roundtrip(tmp_path):
    clips = [_clip(tmp_path, "a"), _clip(tmp_path, "b", text="再见")]
    validate_clips(clips, expected_counts={"fleurs_zh_16k": 2})
    rows = manifest_rows(clips)
    assert rows[0]["text"] == "你好"
    assert len(rows[0]["text_sha256"]) == 16
    assert rows[0]["source"] == "test/a.wav"
    write_manifest(clips, tmp_path / "manifest.csv")
    with open(tmp_path / "manifest.csv", newline="", encoding="utf-8") as f:
        assert list(csv.DictReader(f))[1]["text"] == "再见"


def test_validate_rejects_duplicate_and_empty_text(tmp_path):
    first = _clip(tmp_path, "a")
    with pytest.raises(ValueError):
        validate_clips([first, first], expected_counts={"fleurs_zh_16k": 2})
    with pytest.raises(ValueError):
        validate_clips([_clip(tmp_path, "b", text="  ")], expected_counts={"fleurs_zh_16k": 1})
