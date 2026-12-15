from rawpipe.core.tracing import format_session_table, segment_ms

TURN = {
    "turn": 1,
    "events_ms": {"turn_start": 0, "frame_first": 32, "asr_partial_first": 400, "frame_last": 1000, "up_eof": 1010,
                  "asr_final": 1100, "llm_first_token": 1250, "sentence_first": 1400, "tts_first_audio": 1600,
                  "play_first": 1610, "answer_first": 1610, "play_last": 4000},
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
    for name in ("首字延迟", "端点等待", "ASR最终", "检索", "工具调用", "工具执行", "LLM首token",
                 "切句等待", "TTS首包", "下行排队", "端到端", "说完起", "全程", "打断响应", "清掉音频s"):
        assert name in lines[0]
    assert lines[1].count("-") == 5          # 没有检索和工具调用；没有被打断：最后两列没有数字
    assert lines[2].startswith("均值")


def test_session_table_marks_interrupted_turns():
    trace = {**TURN, "events_ms": {**TURN["events_ms"], "speech_stop": 990, "endpoint": 1000, "play_stop": 1700},
             "interrupt": {"stop_ms": 5.0, "dropped_sec": 2.3}}
    lines = format_session_table([trace]).splitlines()
    assert lines[1].split()[-2:] == ["5", "2.3"]


def test_trace_event_comes_from_the_shared_contract():
    from metrics.events import TraceEvent as Shared

    from rawpipe.core.tracing import TraceEvent

    assert TraceEvent is Shared


def test_events_are_named_by_their_enum_and_serialize_as_strings():
    import json

    from rawpipe.core.tracing import TraceEvent, TurnTrace

    trace = TurnTrace(1)
    trace.mark(TraceEvent.TURN_START)
    trace.mark(TraceEvent.PLAY_LAST)
    trace.mark(TraceEvent.PLAY_LAST)
    assert trace.counts[TraceEvent.PLAY_LAST] == 2
    assert trace.events[TraceEvent.PLAY_LAST] >= trace.events[TraceEvent.TURN_START]
    assert "play_last" in trace.events                      # 枚举和字符串等值同哈希
    dumped = json.loads(json.dumps(trace.to_dict(), ensure_ascii=False))
    assert set(dumped["events_ms"]) == {"turn_start", "play_last"}


def test_turn_trace_writes_the_session_offset_when_given():
    from rawpipe.core.tracing import TraceEvent, TurnTrace

    trace = TurnTrace(3, session_start_sec=1.25)
    trace.mark(TraceEvent.TURN_START)

    assert trace.to_dict()["session_start_ms"] == 1250.0


def test_session_record_roundtrips_with_enum_reason(tmp_path):
    import json

    from rawpipe.core.tracing import EndReason, SessionRecord, write_session_record

    record = SessionRecord(
        session_id="1211-144857",
        started_at="2026-12-11T14:48:57",
        ended_at="2026-12-11T14:50:02",
        duration_sec=64.8,
        end_reason=EndReason.COMPLETED,
        turns=5,
        config={"session": {"lang": "zh"}, "services": {"profile": "support"}},
        system={"name": "rawpipe", "version": "0.2.0", "commit": "a070303", "dirty": True},
        user_id="u1",
        persona_id="xiaoman",
    )

    path = write_session_record(tmp_path, record)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data == {
        "schema": 2,
        "session_id": "1211-144857",
        "started_at": "2026-12-11T14:48:57",
        "ended_at": "2026-12-11T14:50:02",
        "duration_sec": 64.8,
        "end_reason": "completed",
        "turns": 5,
        "config": {"session": {"lang": "zh"}, "services": {"profile": "support"}},
        "system": {"name": "rawpipe", "version": "0.2.0", "commit": "a070303", "dirty": True},
        "error": None,
        "user_id": "u1",
        "persona_id": "xiaoman",
    }
    assert sorted(p.name for p in tmp_path.iterdir()) == ["session.json"]


def test_state_log_kinds_serialize_as_strings():
    import json

    from rawpipe.dialog.session import EventKind

    row = [0.0, "听", EventKind.SPEECH_START, "用户在说"]
    assert json.loads(json.dumps(row))[2] == "speech_start"


def test_render_table_aligns_by_display_width():
    from rawpipe.core.tracing import render_table

    def disp(s: str) -> int:
        return sum(2 if ord(c) > 0x2E7F else 1 for c in s)

    lines = render_table(["名字", "值"], [["中文", "1"], ["ab", "22"]]).splitlines()
    starts = [disp(lines[0][:lines[0].index("值")]), disp(lines[1][:lines[1].index("1")]),
              disp(lines[2][:lines[2].index("22")])]
    assert len(set(starts)) == 1
