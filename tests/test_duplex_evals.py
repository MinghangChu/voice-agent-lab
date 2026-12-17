"""全双工打断集与回声对照组驱动：假引擎，合成输入，不加载模型。"""

import asyncio

import numpy as np

from rawpipe.audio.format import SAMPLE_RATE, write_wav
from rawpipe.core.config import SessionConfig
from rawpipe.evals import duplex as duplex_evals
from rawpipe.services.edgein_engine import FakeDuplexEngine
from rawpipe.services.factory import DuplexServices


def loud(sec: float) -> bytes:
    return np.full(int(sec * SAMPLE_RATE), 3000, dtype=np.int16).tobytes()


def test_bargein_case_interrupts_and_completes_new_reply(tmp_path):
    write_wav(tmp_path / "q.wav", loud(0.3), SAMPLE_RATE)
    write_wav(tmp_path / "i.wav", loud(0.2), SAMPLE_RATE)
    engine = FakeDuplexEngine(replies=["第一答。", "第二答。"], reply_sec=0.5)
    services = DuplexServices(engine=engine, vad=None)
    case = {"id": 1, "offset": 0.1, "question_file": "q.wav", "interrupt_file": "i.wav"}
    out = tmp_path / "out"

    result = asyncio.run(duplex_evals.run_bargein_case(
        services, SessionConfig(), case, tmp_path, out, echo_db=None))

    assert result["success"] is True, result
    assert result["interrupted"] is True and result["completed"] is True
    assert result["clean"] is True and result["dropped_sec"] > 0
    assert (out / "trace_1.jsonl").is_file() and (out / "reply_1.wav").is_file()


def test_echo_control_reports_completed_session_without_interruption(tmp_path):
    engine = FakeDuplexEngine(reply="你好。", reply_sec=0.2)
    services = DuplexServices(engine=engine, vad=None)
    out = tmp_path / "echo"

    result = asyncio.run(duplex_evals.run_echo_control(
        services, SessionConfig(), loud(0.3), out, echo_db=None))

    assert result["self_interrupted"] is False
    assert result["completed"] is True and result["turns"] == 1
    assert (out / "trace.jsonl").is_file() and (out / "mic.wav").is_file()
