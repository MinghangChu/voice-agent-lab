"""torch 版 kokoro 的纯函数测试（不加载模型）。"""

from rawpipe.tts import (DEFAULT_SPEAKER_V11, KOKORO_V11_DIR, default_speaker_for,
                         has_v11_zh, pick_torch_tts_dir, v11_zh_speakers)

SR = 24000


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
