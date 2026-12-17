"""路线 3 的 VAD 输入门控：只在播放及尾音窗口内生效，缓冲确认后按序放行。"""

import numpy as np

from rawpipe.audio.format import FRAME_BYTES, frames_for
from rawpipe.core.config import BargeGuard
from rawpipe.endpointing.input_gate import VadInputGate


def pcm(amp: int, tag: int = 0) -> bytes:
    x = np.full(FRAME_BYTES // 2, amp, dtype=np.int16)
    x[0] = amp + tag
    return x.tobytes()


def silence() -> bytes:
    return bytes(FRAME_BYTES)


class ScriptVAD:
    def __init__(self, speech: list[bool], threshold: float = 0.5):
        self.speech = speech
        self.threshold = threshold
        self.last = 0.0
        self.n = 0
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def feed(self, frame: bytes) -> bool:
        hit = self.speech[self.n] if self.n < len(self.speech) else False
        self.n += 1
        self.last = 1.0 if hit else 0.0
        return hit


def test_echo_during_playback_is_replaced_with_silence_frames():
    guard = BargeGuard(min_speech_sec=0.2, vad_threshold=0.7, min_dbfs=-35.0, tail_sec=0.0)
    lookahead = frames_for(guard.min_speech_sec)
    vad = ScriptVAD([True] * 50)
    gate = VadInputGate(vad, guard)
    gate.notify_playback(True)
    assert vad.threshold == 0.7

    outputs: list[bytes] = []
    echo = pcm(100)                     # 约 -50dBFS，低于 -35dBFS 门槛
    for _ in range(lookahead + 2):
        outputs.extend(gate.process(echo))
    assert len(outputs) == 3            # 缓冲填满后每帧产出占位静音
    assert all(frame == silence() for frame in outputs)
    assert vad.n == lookahead + 2       # VAD 仍逐帧看了原始输入


def test_confirmed_speech_is_released_in_order_after_lookahead():
    guard = BargeGuard(min_speech_sec=0.2, vad_threshold=0.7, min_dbfs=-35.0, tail_sec=0.0)
    lookahead = frames_for(guard.min_speech_sec)
    frames = [pcm(3000, i) for i in range(lookahead + 4)]
    vad = ScriptVAD([True] * len(frames))
    gate = VadInputGate(vad, guard)
    gate.notify_playback(True)

    released: list[bytes] = []
    for i, frame in enumerate(frames):
        out = gate.process(frame)
        if i < lookahead - 1:
            assert out == []
        else:
            assert len(out) == 1 and out[0] == frames[i - lookahead + 1]
        released.extend(out)
    assert released == frames[:len(frames) - (lookahead - 1)]

    # 播放结束且尾音窗口为 0：下一帧先放完缓冲的帧，再原样放行未门控的新帧
    gate.notify_playback(False)
    fresh = pcm(4000, 99)
    out = gate.process(fresh)
    assert out == frames[len(frames) - (lookahead - 1):] + [fresh]
    assert vad.threshold == 0.5
    assert vad.resets >= 2


def test_tail_window_keeps_guarding_then_deactivates():
    now = [10.0]
    guard = BargeGuard(min_speech_sec=0.2, vad_threshold=0.7, min_dbfs=-35.0, tail_sec=0.1)
    vad = ScriptVAD([True] * 50)
    gate = VadInputGate(vad, guard, clock=lambda: now[0])
    gate.notify_playback(True)
    gate.process(pcm(100))
    assert vad.n == 1
    gate.notify_playback(False)

    now[0] = 10.05                     # 还在尾音窗口内
    low = pcm(100)
    gate.process(low)
    assert vad.n == 2

    now[0] = 10.2                      # 窗口已过
    fresh = pcm(4000, 7)
    out = gate.process(fresh)
    assert vad.n == 2                  # 不再调用 VAD
    assert out[-1] == fresh
    assert vad.threshold == 0.5


def test_threshold_is_only_raised_while_guarding_and_none_keeps_base():
    guard = BargeGuard(min_speech_sec=0.2, vad_threshold=None, min_dbfs=-35.0, tail_sec=0.0)
    vad = ScriptVAD([True] * 10, threshold=0.6)
    gate = VadInputGate(vad, guard)
    gate.notify_playback(True)
    assert vad.threshold == 0.6
    gate.notify_playback(False)
    gate.process(pcm(100))
    assert vad.threshold == 0.6


def test_gate_has_no_endpoint_or_utterance_events():
    import rawpipe.endpointing.input_gate as module

    assert not hasattr(module, "Endpointer")
    assert not hasattr(module, "EOTModel")
    guard = BargeGuard(min_speech_sec=0.2, vad_threshold=None, min_dbfs=-35.0, tail_sec=0.0)
    gate = VadInputGate(ScriptVAD([True] * 10), guard)
    out = gate.process(pcm(3000))
    assert isinstance(out, list) and all(isinstance(f, bytes) for f in out)
