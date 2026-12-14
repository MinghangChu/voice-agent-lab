"""用假识别测 ASR 评测集：CER / WER、二次识别对比、结果落盘。不需要模型。

真模型的数据集回归不在单元测试里跑（FLEURS / CANDOR 在仓库外），
这里只保证评测逻辑本身正确；真实数字用 `python -m rawpipe eval-asr` 复现。
"""

import asyncio
import json
import wave

import numpy as np
import pytest

from rawpipe.evals import asr as evals

SR = 16000


class FakeStreamingSTT:
    """按顺序返回文本的流式识别。"""

    def __init__(self, texts):
        self.texts = list(texts)
        self.resets = 0

    def reset(self):
        self.resets += 1

    async def feed(self, frame: bytes) -> str:
        return ""

    async def finish(self) -> str:
        return self.texts.pop(0)


class FakeTwoPass:
    """按顺序返回文本的离线识别。"""

    kind = "fake"

    def __init__(self, texts):
        self.texts = list(texts)

    async def recognize(self, pcm: bytes) -> str:
        return self.texts.pop(0)


def make_set(tmp_path, items, as_dict=False):
    """items: [(文件名, 参考文本)]，每个 wav 是 0.1 秒的哔声。"""
    d = tmp_path / "set"
    d.mkdir()
    for name, _ in items:
        pcm = (3000 * np.ones(SR // 10, np.int16)).tobytes()
        with wave.open(str(d / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm)
    manifest = [{"file": name, "text": ref, "seconds": 0.1} for name, ref in items]
    payload = {"items": manifest} if as_dict else manifest
    (d / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def run(set_dir, stt, out, **kw):
    return asyncio.run(evals.eval_asr_set(stt, set_dir, out, **kw))


def test_chinese_uses_cer_and_two_pass_replaces_the_score(tmp_path):
    set_dir = make_set(tmp_path, [("a.wav", "你好世界"), ("b.wav", "今天几号")], as_dict=True)
    out = tmp_path / "out"
    result = run(set_dir, FakeStreamingSTT(["你好", "今天几号"]), out,
                 stt2=FakeTwoPass(["你好世界", "今天几号"]), lang="zh")

    assert result["metric"] == "cer" and result["n"] == 2
    assert [r["error"] for r in result["rows"]] == [0.5, 0.0]
    assert [r["error2"] for r in result["rows"]] == [0.0, 0.0]
    assert result["stream"]["error_mean"] == 0.25
    assert result["two_pass"]["error_mean"] == 0.0
    assert result["rows"][0]["hyp"] == "你好" and result["rows"][0]["hyp2"] == "你好世界"

    saved = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert saved["metric"] == "cer" and saved["rows"][0]["ref"] == "你好世界"


def test_english_uses_wer(tmp_path):
    set_dir = make_set(tmp_path, [("a.wav", "Hello, world!"), ("b.wav", "one two three")])
    result = run(set_dir, FakeStreamingSTT(["hello world", "one three"]), tmp_path / "out", lang="en")

    assert result["metric"] == "wer"
    assert [r["error"] for r in result["rows"]] == pytest.approx([0.0, 1 / 3], abs=1e-4)
    assert result["two_pass"] is None


def test_limit_and_stt_reset_per_item(tmp_path):
    set_dir = make_set(tmp_path, [("a.wav", "你好"), ("b.wav", "再见")])
    stt = FakeStreamingSTT(["你好"])
    result = run(set_dir, stt, tmp_path / "out", lang="zh", limit=1)

    assert result["n"] == 1 and len(stt.texts) == 0
    assert stt.resets == 1


def test_manifest_must_have_file_and_text(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps([{"file": "a.wav"}]), encoding="utf-8")
    try:
        evals.load_asr_set(d)
    except ValueError as e:
        assert "缺少 file 或 text" in str(e)
    else:
        raise AssertionError("应该报错")
