from rawpipe.tracing import format_session_table, segment_ms

TURN = {
    "turn": 1,
    "events_ms": {"turn_start": 0, "frame_first": 32, "asr_partial_first": 400, "frame_last": 1000, "up_eof": 1010,
                  "asr_final": 1100, "llm_first_token": 1250, "sentence_first": 1400, "tts_first_audio": 1600,
                  "play_first": 1610, "play_last": 4000},
    "counts": {},
    "queue_wait_ms": {},
    "n_user_chars": 12,
}


def test_segment_ms_is_the_difference_or_none():
    assert segment_ms(TURN, "frame_last", "play_first") == 610
    assert segment_ms(TURN, "frame_last", "missing") is None


def test_session_table_renders_every_column():
    trace = {**TURN, "events_ms": {**TURN["events_ms"], "speech_start": 0, "speech_stop": 990, "endpoint": 1000}}
    lines = format_session_table([trace]).splitlines()
    assert len(lines) == 3                                        # 表头 + 一轮 + 均值
    for name in ("首字延迟", "端点等待", "ASR最终", "LLM首token", "切句等待", "TTS首包", "下行排队",
                 "端到端", "说完起", "全程", "打断响应", "清掉音频s"):
        assert name in lines[0]
    assert lines[1].count("-") == 2                               # 没有被打断：最后两列没有数字
    assert lines[2].startswith("均值")


def test_session_table_marks_interrupted_turns():
    trace = {**TURN, "events_ms": {**TURN["events_ms"], "speech_stop": 990, "endpoint": 1000, "play_stop": 1700},
             "interrupt": {"stop_ms": 5.0, "dropped_sec": 2.3}}
    lines = format_session_table([trace]).splitlines()
    assert lines[1].split()[-2:] == ["5", "2.3"]
