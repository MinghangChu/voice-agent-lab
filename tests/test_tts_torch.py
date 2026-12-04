"""torch 版 kokoro 的纯函数测试（不加载模型）。"""

import numpy as np

from rawpipe.tts import trim_silence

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
