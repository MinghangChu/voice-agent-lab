"""torch 版 kokoro 的纯函数测试（不加载模型）。"""

import numpy as np

from rawpipe.tts import (DEFAULT_SPEAKER_V11, KOKORO_V11_DIR, default_speaker_for,
                         has_v11_zh, pick_torch_tts_dir, trim_silence, v11_zh_speakers)

SR = 24000


def test_trim_silence_keeps_speech_and_margin():
    x = np.zeros(SR, dtype=np.float32)
    start, length = SR // 2, SR // 4
    t = np.arange(length) / SR
    x[start:start + length] = 0.3 * np.sin(2 * np.pi * 440 * t)

    y = trim_silence(x, SR, threshold_db=-45.0, margin_sec=0.02)

    expected = length + 2 * int(0.02 * SR)
    assert abs(y.size - expected) <= 2
    assert np.abs(y).max() > 0.2        # 语音没被裁掉


def test_trim_silence_all_silence_returns_empty():
    assert trim_silence(np.zeros(SR, dtype=np.float32), SR).size == 0


def test_trim_silence_short_input_is_returned_as_is():
    x = np.zeros(10, dtype=np.float32)      # 不足一个 10ms 帧
    assert trim_silence(x, SR).size == x.size


def _fake_v11(root):
    d = root / KOKORO_V11_DIR
    (d / "voices").mkdir(parents=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "kokoro-v1_1-zh.pth").write_bytes(b"x")
    for name in ("zf_001", "zm_010", "af_maple"):
        (d / "voices" / f"{name}.pt").write_bytes(b"x")
    return d


def test_has_v11_zh_requires_config_and_weights(tmp_path):
    d = tmp_path / KOKORO_V11_DIR
    d.mkdir()
    assert not has_v11_zh(d)
    (d / "config.json").write_text("{}", encoding="utf-8")
    assert not has_v11_zh(d)
    (d / "kokoro-v1_1-zh.pth").write_bytes(b"x")
    assert has_v11_zh(d)


def test_v11_speakers_only_lists_chinese_voices(tmp_path):
    _fake_v11(tmp_path)
    assert v11_zh_speakers(tmp_path / KOKORO_V11_DIR) == ["zf_001", "zm_010"]


def test_pick_torch_tts_dir_prefers_v11_and_respects_old_speakers(tmp_path):
    _fake_v11(tmp_path)
    assert pick_torch_tts_dir(tmp_path) == KOKORO_V11_DIR
    assert pick_torch_tts_dir(tmp_path, "zh", "zf_001") == KOKORO_V11_DIR
    assert pick_torch_tts_dir(tmp_path, "zh", "zf_xiaoxiao") == "tts-kokoro-82m-torch"
    assert pick_torch_tts_dir(tmp_path, "en") == "tts-kokoro-82m-torch"


def test_pick_torch_tts_dir_falls_back_without_v11(tmp_path):
    assert pick_torch_tts_dir(tmp_path) == "tts-kokoro-82m-torch"


def test_default_speaker_for():
    assert default_speaker_for("zh", True) == DEFAULT_SPEAKER_V11 == "zf_001"
    assert default_speaker_for("zh", False) == "zf_xiaoxiao"
    assert default_speaker_for("en") == "af_heart"
