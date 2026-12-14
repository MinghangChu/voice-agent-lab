"""端点检测器的防抖规则。只喂有声/无声的帧序列，不需要任何模型。"""

from rawpipe.endpointing.detector import Endpointer, segments_from_flags


def run(ep: Endpointer, n_speech: int, n_silence: int, tail_speech: int = 0) -> list[tuple[str, int]]:
    """喂 n_speech 帧有声、n_silence 帧无声，返回全部事件。"""
    events = []
    frames = [True] * n_speech + [False] * n_silence + [True] * tail_speech
    for f in frames:
        events += ep.feed(f)
    return events


def test_speech_then_silence_fires_start_at_onset_and_end_after_min_silence():
    ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.6)
    events = run(ep, n_speech=30, n_silence=30)
    # 起点记为第一帧，不是确认开口的第 4 帧
    assert events[0] == ("speech_start", 0)
    # 0.6s = 18.75 帧，取整 19 帧。说完后的第 19 帧无声才判端点，终点记为第一帧无声
    assert events[1] == ("speech_end", 30)
    assert len(events) == 2                                        # 之后的静音不再触发任何事件


def test_short_burst_does_not_start():
    ep = Endpointer(min_speech_sec=0.12)
    assert run(ep, n_speech=3, n_silence=40) == []             # 3 帧 < 0.12s，不起作用
    assert ep.feed(True) is not None                              # 没在说话时 feed 只会返回空列表或事件


def test_short_pause_inside_utterance_does_not_end():
    ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.6)
    events = run(ep, n_speech=30, n_silence=10, tail_speech=30)   # 句中停 0.32s
    assert [e[0] for e in events] == ["speech_start"]


def test_long_pause_inside_utterance_cuts():
    """句中停顿长于 min_silence 就被切断：端点截断就是这么发生的。"""
    ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.3)
    events = run(ep, n_speech=30, n_silence=12, tail_speech=30)   # 句中停 0.38s
    assert events == [("speech_start", 0), ("speech_end", 30), ("speech_start", 42)]


def test_max_utterance_forces_end():
    ep = Endpointer(min_speech_sec=0.12, max_utterance_sec=1.0)
    events = [ev for _ in range(32) for ev in ep.feed(True)]      # 一直有声，喂到 1.0s = 31.25 帧
    assert events == [("speech_start", 0), ("speech_end", 32)]
    assert ep.in_speech is False                                   # 强制结束后回到「没在说话」


def test_min_speech_can_be_raised_mid_run():
    """播放期间把 min_speech 调大：已经攒了几帧的有声要重新攒够才行。"""
    ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.6)
    assert [e for _ in range(3) for e in ep.feed(True)] == []       # 3 帧，还没到 0.12s
    ep.min_speech_sec = 0.3
    assert [e for _ in range(5) for e in ep.feed(True)] == []       # 共 8 帧 = 0.26s，还不够 0.3s
    assert ep.feed(True) == [("speech_start", 0)]                   # 第 9 帧 = 0.29s → 取整 9 帧够了


def test_brief_dip_does_not_break_the_speech_run():
    """开口防抖中间掉下去 1~2 帧不算断开；掉太久才从头数。

    W2 实测：插话「等一等」里「等」字有一帧能量偏低，被判成无声，连续有声的计数被打断，
    判开口晚了 290ms，而且开头那个词丢了。
    """
    ep = Endpointer(min_speech_sec=0.12)          # 要 4 帧连续有声
    for _ in range(3):
        assert ep.feed(True) == []
    assert ep.feed(False) == []                    # 掉 1 帧：不算断开
    assert ep.feed(True) == [("speech_start", 0)]  # 第 4 帧有声就够了，起点仍是第 0 帧

    ep.reset()
    for _ in range(3):
        ep.feed(True)
    for _ in range(3):                             # 掉 3 帧：超过 max_gap=2，断开
        assert ep.feed(False) == []
    for _ in range(3):
        assert ep.feed(True) == []
    assert ep.feed(True) == [("speech_start", 6)]  # 从头数了 4 帧，起点是掉帧之后的第一帧（第 6 帧）


def test_segments_from_flags():
    assert segments_from_flags([False, True, True, False, False, True], frame_sec=0.5) == [(0.5, 1.5), (2.5, 3.0)]


def test_speech_resuming_right_after_endpoint_is_a_new_utterance():
    """判说完之后马上又开口：是新的一句话，要重新做开口防抖，起点记在新的位置。

    2026-12-07 跑 Full-Duplex-Bench 时暴露的问题：说完后没有清掉「连续有声帧数」，
    紧接着的一帧有声会沿用上一句的起点（at=0）直接判开口。起点太旧，session._listen
    在缓存里找不到它，整个会话以 StopIteration 崩掉。
    """
    for gap in (0, 1, 2):                    # 端点之后隔 0~2 帧又开口（不超过 max_gap，不会被当作断开）
        ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.3)
        frames = [True] * 30 + [False] * (9 + gap) + [True] * 4
        events = []
        for f in frames:
            events += ep.feed(f)
        assert events == [("speech_start", 0), ("speech_end", 30), ("speech_start", 39 + gap)], f"gap={gap}"


def test_forced_end_also_resets_the_speech_run():
    ep = Endpointer(min_speech_sec=0.12, min_silence_sec=0.3, max_utterance_sec=0.5)   # 0.5s = 16 帧
    events = []
    for f in [True] * 16 + [False, True] * 3:
        events += ep.feed(f)
    # 第 16 帧强制判说完；之后那一下有声只有隔帧出现，攒不够 0.12s，不该再判开口
    assert [e[0] for e in events] == ["speech_start", "speech_end"]
