"""路线 3/4 的打断集与回声对照组（全双工引擎，模拟麦克风含回声）。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ..audio.format import PLAY_FRAME_SEC, SAMPLE_RATE, read_wav_16k_mono, write_wav
from ..audio.sim import SimMic, silence
from ..audio.sinks import FileSink
from ..core.config import SessionConfig
from ..core.tracing import TraceEvent, TraceWriter, now
from ..dialog.duplex_session import run_duplex_session
from ..services.factory import DuplexServices
from .common import active_range, lead_silence, level_in_speech

TAIL_MAX_SEC = 60.0


def _mic_with_tail(user_pcm: bytes, echo_db: float | None) -> SimMic:
    audio_sec = len(user_pcm) / (2 * SAMPLE_RATE)
    return SimMic(user_pcm, total_sec=audio_sec + TAIL_MAX_SEC, echo_db=echo_db)


async def run_bargein_case(services: DuplexServices, config: SessionConfig, case: dict,
                           set_dir: Path, out: Path, *, echo_db: float | None = -30.0) -> dict:
    """跑一例打断：回答首帧开始播后 offset 秒注入插话。模型自己决定是否停播与回答。"""
    out.mkdir(parents=True, exist_ok=True)
    question = read_wav_16k_mono(set_dir / case["question_file"])
    interrupt = read_wav_16k_mono(set_dir / case["interrupt_file"])
    lead = lead_silence(interrupt)
    mic = _mic_with_tail(silence(0.5) + question, echo_db)
    sink = FileSink(out / f"reply_{case['id']}.wav", services.engine.sample_rate,
                    realtime=True, on_play=mic.heard)
    counts: dict[str, int] = defaultdict(int)
    said_at: list[float | None] = [None]

    def on_event(kind: str, trace) -> None:
        counts[kind] += 1
        if kind == "play_first" and counts[kind] == 1:
            said_at[0] = now() + case["offset"] + lead
            mic.say(interrupt, delay_sec=case["offset"])
        elif kind in ("play_done", "no_reply"):
            mic.stopped = True

    records = await run_duplex_session(mic, sink, services, config, on_event=on_event)
    writer = TraceWriter(out / f"trace_{case['id']}.jsonl")
    for record in records:
        writer.write(record)
    writer.close()

    res: dict = {"id": case["id"], "offset": case["offset"], "success": False, "fail": []}
    hit = next((i for i, record in enumerate(records) if TraceEvent.BARGE_IN in record.events), None)
    if hit is None:
        if (records and TraceEvent.PLAY_LAST in records[0].events and said_at[0] is not None
                and records[0].events[TraceEvent.PLAY_LAST] < said_at[0]):
            res["invalid"] = True
            res["played_sec"] = round(records[0].text.get("frames_played", 0) * PLAY_FRAME_SEC, 1)
            res["fail"].append(f"无效：回答只播了 {res['played_sec']}s 就结束了，插话排在 {case['offset']}s")
        else:
            res["fail"].append("插话没有引起打断")
        return res

    old = records[hit]
    new = records[hit + 1] if hit + 1 < len(records) else None
    info = old.text.get("interrupt", {})
    res.update({"interrupted": True, "dropped_sec": info.get("dropped_sec", 0.0),
                "llm_pending": info.get("llm_pending"), "lead_ms": round(lead * 1000)})
    if TraceEvent.PLAY_STOP in old.events and said_at[0] is not None:
        res["stop_ms"] = round((old.events[TraceEvent.PLAY_STOP] - said_at[0]) * 1000)
    else:
        res["fail"].append("没有在播放中打断")
    if new is None:
        res["fail"].append("插话之后没有新的回复")
        return res
    res["asr_text"] = None
    res["cer"] = None
    res["completed"] = TraceEvent.PLAY_LAST in new.events
    if (TraceEvent.PLAY_FIRST in new.events and TraceEvent.SPEECH_STOP in new.events):
        res["new_e2e_ms"] = round(
            (new.events[TraceEvent.PLAY_FIRST] - new.events[TraceEvent.SPEECH_STOP]) * 1000)
    played = new.text.get("frames_played", 0)
    produced = new.text.get("frames_produced", -1)
    res["clean"] = played == produced
    res["played_sec"] = round(played * PLAY_FRAME_SEC, 2)
    if not res["clean"]:
        res["fail"].append(f"停得不干净 播出 {played} 帧 / 产出 {produced} 帧")
    if not res["completed"]:
        res["fail"].append("新回复没有播完")
    res["success"] = not res["fail"]
    return res


async def run_echo_control(services: DuplexServices, config: SessionConfig, question_pcm: bytes,
                           out: Path, *, echo_db: float | None) -> dict:
    """只放回声、用户不插话。出现 barge_in 就是一次自打断。"""
    out.mkdir(parents=True, exist_ok=True)
    mic = _mic_with_tail(silence(0.5) + question_pcm, echo_db)
    sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)

    def on_event(kind: str, trace) -> None:
        if kind in ("play_done", "no_reply"):
            mic.stopped = True

    records = await run_duplex_session(mic, sink, services, config, on_event=on_event)
    writer = TraceWriter(out / "trace.jsonl")
    for record in records:
        writer.write(record)
    writer.close()
    write_wav(out / "mic.wav", mic.heard_pcm)
    return {
        "echo_db": echo_db,
        "self_interrupted": any(TraceEvent.BARGE_IN in record.events for record in records),
        "turns": len(records),
        "reply_sec": round(records[0].text.get("frames_played", 0) * PLAY_FRAME_SEC, 2) if records else 0,
        "completed": bool(records) and TraceEvent.PLAY_LAST in records[0].events,
        "user_dbfs": round(level_in_speech(mic.user, active_range(mic.user)), 1),
        "echo_dbfs": round(level_in_speech(mic.room, active_range(mic.room)), 1),
        "guard": config.guard.model_dump(),
    }
