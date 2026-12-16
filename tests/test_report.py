"""命令行报表：ASR 评测表和打断评测表的列。"""

from rawpipe.cli.report import asr_summary, asr_table, case_line, case_row, opt


def test_opt_handles_missing_values():
    assert opt(None) == "-" and opt(12.4) == "12" and opt(0.123, "{:.0%}") == "12%"


def test_asr_table_without_two_pass():
    result = {"two_pass": None, "rows": [
        {"file": "a.wav", "seconds": 1.2, "error": 0.1, "ms": 90.0},
        {"file": "b.wav", "seconds": 2.0, "error": 0.0, "ms": 80.0},
    ]}
    text = asr_table(result, "字错误率")
    assert "流式字错误率" in text and "二次" not in text
    assert "a.wav" in text and "b.wav" in text
    assert "10.0%" in text


def test_asr_table_with_two_pass_adds_columns():
    result = {"two_pass": {"error_mean": 0.05}, "rows": [
        {"file": "/very/long/path/set/a.wav", "seconds": 1.2, "error": 0.1, "ms": 90.0,
         "error2": 0.05, "ms2": 120.0},
    ]}
    text = asr_table(result, "字错误率")
    assert "二次字错误率" in text and "5.0%" in text
    assert "set/a.wav" in text and "/very/long/path" not in text


def test_asr_summary_prints_each_metric():
    result = {"n": 2, "stream": {"error_mean": 0.1, "error_median": 0.1, "ms_mean": 90.0, "ms_p95": 99.0},
              "two_pass": {"error_mean": 0.05, "error_median": 0.05, "ms_mean": 120.0, "ms_p95": 150.0}}
    text = asr_summary(result, "字错误率")
    assert "流式字错误率" in text and "二次字错误率" in text and "n=2" in text


def test_case_line_and_row():
    ok = {"success": True, "stop_ms": 210, "dropped_sec": 1.2, "asr_text": "新问题", "cer": 0.0, "played_sec": 3.0,
          "id": 1, "offset": 0.8, "detect_ms": 180, "llm_stop_ms": 90, "tts_stop_ms": 100, "fail": []}
    assert "停播 210ms" in case_line(ok)
    assert case_row(ok)[-2] == "是"

    bad = {"success": False, "fail": ["停得慢 800ms"], "id": 2, "offset": 1.2}
    assert case_line(bad) == "失败：停得慢 800ms"
    assert case_row(bad)[-1] == "停得慢 800ms" and case_row(bad)[2] == "-"


def test_case_line_and_row_without_asr_text():
    route2 = {"success": True, "stop_ms": 180, "dropped_sec": 0.6, "asr_text": None, "cer": None,
              "played_sec": 2.0, "id": 3, "offset": 0.3, "detect_ms": None, "llm_stop_ms": None,
              "tts_stop_ms": None, "fail": []}
    assert "无 ASR 文本" in case_line(route2)
    assert case_row(route2)[-2] == "是" and case_row(route2)[5] == "-"
