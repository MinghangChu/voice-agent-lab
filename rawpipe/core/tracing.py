r"""埋点：每一轮对话记录一条时间线。

所有时间点都用 time.perf_counter()（单调时钟），不受系统时间跳变影响。
事件名第一次出现时记下，之后只累加次数。
"""

import enum
import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from metrics.events import TraceEvent

REPO_ROOT = Path(__file__).resolve().parents[2]


def now() -> float:
    return time.perf_counter()


class EndReason(str, enum.Enum):
    """一次会话是怎么结束的。值写进 session.json。"""

    COMPLETED = "completed"          # 浏览器发 end，手头的回复播完
    BROWSER_GONE = "browser_gone"    # 连接断开，没收到 end
    START_TIMEOUT = "start_timeout"  # 连上后一直没有 start
    ERROR = "error"                  # 会话或 worker 抛错
    CAPTURE_EOF = "capture_eof"      # 文件回放的输入播完


def system_info() -> dict[str, Any]:
    """写进 session.json 的代码版本：包版本 + 启动时的 git 状态。"""
    from .. import __version__

    commit = dirty = None
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10)
        status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
        if head.returncode == 0:
            commit = head.stdout.strip()
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"name": "rawpipe", "version": __version__, "commit": commit, "dirty": dirty}


@dataclass
class SessionRecord:
    """一次会话的元数据，写到会话目录的 session.json。"""

    session_id: str
    started_at: str
    ended_at: str
    duration_sec: float
    end_reason: EndReason
    turns: int
    config: dict[str, Any]
    system: dict[str, Any]
    error: str | None = None
    user_id: str | None = None
    persona_id: str | None = None
    schema: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_sec": round(self.duration_sec, 3),
            "end_reason": self.end_reason.value,
            "turns": self.turns,
            "config": self.config,
            "system": self.system,
            "error": self.error,
            "user_id": self.user_id,
            "persona_id": self.persona_id,
        }


def write_session_record(directory: str | Path, record: SessionRecord) -> Path:
    """写到 <directory>/session.json。先写临时文件再替换，避免留下半截 JSON。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "session.json"
    tmp = directory / ".session.json.tmp"
    tmp.write_text(json.dumps(record.to_dict(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


class TurnText(TypedDict, total=False):
    """写进一轮记录的文本字段。键名就是 trace.jsonl 里的字段名。"""

    aborted: bool
    asr_text: str
    audio_end_ms: int | None
    audio_start_ms: int | None
    backchannel: int
    browser_rtt_ms: float
    asr_1pass: str
    asr_2pass_ms: float
    asr_2pass_note: str
    entity_hold_partial: str
    eot_checks: list[dict[str, Any]]
    frames_played: int
    frames_produced: int
    interrupt: dict[str, Any]
    interrupted: bool
    merged_prefix: str
    n_user_chars: int
    no_reply: bool
    note: str
    partial_first: str
    partial_last: str
    proactive: bool
    prompt: str
    prompt_context: dict[str, Any]
    reply_raw: str
    response_reason: str | None
    response_status: str | None
    sample_end: int | None
    sample_start: int | None
    played_samples: int | None
    emitted_samples: int | None
    stop_reason: str | None
    sentences: list[str]
    state_log: list[list[Any]]
    retrieved: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tts_synth_ms: list[float]


def _ms(x: float) -> float:
    return round(x * 1000, 1)


class TurnTrace:
    """一轮对话的时间线。"""

    def __init__(self, turn_id: int, session_start_sec: float | None = None):
        self.turn_id = turn_id
        self.session_start_sec = session_start_sec   # 本轮 turn_start 距会话起点的秒数
        self.wall_time = datetime.now().isoformat(timespec="seconds")
        self.events: dict[str, float] = {}      # 事件名 -> perf_counter（第一次出现）
        self.counts: dict[str, int] = {}        # 事件名 -> 出现次数
        self.text: TurnText = {}                # 要写进日志的文本字段
        self._waits: dict[str, list[float]] = {}  # 队列名 -> 每个元素的排队秒数
        self._busy: dict[str, float] = {}       # 阶段名 -> 累计处理秒数

    def mark(self, name: TraceEvent, at: float | None = None) -> None:
        """记一个事件。第一次出现时记时间，之后只加次数；at 用于补记已经发生的时刻。"""
        t = now() if at is None else at
        if name not in self.events:
            self.events[name] = t
        self.counts[name] = self.counts.get(name, 0) + 1

    def wait(self, queue: str, enqueued_at: float) -> None:
        """记录一个队列元素从入队到出队等了多久。"""
        self._waits.setdefault(queue, []).append(now() - enqueued_at)

    def busy(self, stage: str, seconds: float) -> None:
        """记录某个阶段实际在处理的时间（不含等待）。"""
        self._busy[stage] = self._busy.get(stage, 0.0) + seconds

    def to_dict(self) -> dict[str, Any]:
        base = self.events[TraceEvent.TURN_START]
        return {
            "turn": self.turn_id,
            **({"session_start_ms": _ms(self.session_start_sec)} if self.session_start_sec is not None else {}),
            "wall_time": self.wall_time,
            "events_ms": {k: _ms(t - base) for k, t in self.events.items()},
            "counts": self.counts,
            "busy_ms": {k: _ms(v) for k, v in self._busy.items()},
            "queue_wait_ms": {
                q: {"n": len(w), "max": _ms(max(w)), "mean": _ms(sum(w) / len(w))}
                for q, w in self._waits.items()
            },
            **self.text,
        }


def segment_ms(trace: dict[str, Any], start: str, end: str) -> float | None:
    """从一条日志里取 (end - start)，单位 ms。缺事件返回 None。"""
    a = trace.get("events_ms", {}).get(start)
    b = trace.get("events_ms", {}).get(end)
    if a is None or b is None:
        return None
    return b - a


class TraceWriter:
    """把每轮的时间线追加写到 JSONL 文件。"""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")

    def write(self, trace: TurnTrace) -> None:
        self._f.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def load_traces(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# 一轮从用户开口算起，「说完了」由端点检测判定。
#   speech_start ... asr_partial_first ... speech_stop ... endpoint ... asr_final ... play_first
#   用户开口          第一个 partial        最后一帧语音    判说完      ASR 收尾      听到第一个字
#
# 开了二次识别（--asr-2pass）时，endpoint 和 asr_final 之间多一个 asr_2pass，
# 「ASR最终」这一列包含第二遍的耗时（trace 里的 asr_2pass_ms 是它单独的耗时）。
#
# 「端到端」从 endpoint 起算，和 W1 的 frame_last → play_first 同口径，可以直接和 W1 的 1304ms 比。
# 「说完起」从真实说完的最后一帧起算 = 端到端 + 端点等待，是用户实际感受到的延迟。
SESSION_SEGMENTS = [
    ("首字延迟", TraceEvent.SPEECH_START, TraceEvent.ASR_PARTIAL_FIRST),
    ("端点等待", TraceEvent.SPEECH_STOP, TraceEvent.ENDPOINT),
    ("ASR最终", TraceEvent.ENDPOINT, TraceEvent.ASR_FINAL),
    ("检索", TraceEvent.ASR_FINAL, TraceEvent.RETRIEVE),
    ("工具调用", TraceEvent.RETRIEVE, TraceEvent.TOOL_CALL),
    ("工具执行", TraceEvent.TOOL_CALL, TraceEvent.TOOL_RESULT),
    ("LLM首token", TraceEvent.ASR_FINAL, TraceEvent.LLM_FIRST_TOKEN),
    ("切句等待", TraceEvent.LLM_FIRST_TOKEN, TraceEvent.SENTENCE_FIRST),
    ("TTS首包", TraceEvent.SENTENCE_FIRST, TraceEvent.TTS_FIRST_AUDIO),
    ("下行排队", TraceEvent.TTS_FIRST_AUDIO, TraceEvent.ANSWER_FIRST),
]
SESSION_E2E = ("端到端", TraceEvent.ENDPOINT, TraceEvent.ANSWER_FIRST)
SESSION_FROM_SPEECH = ("说完起", TraceEvent.SPEECH_STOP, TraceEvent.ANSWER_FIRST)
SESSION_WHOLE = ("全程", TraceEvent.ENDPOINT, TraceEvent.PLAY_LAST)


def render_table(header: list[str], rows: list[list[str]]) -> str:
    """按显示宽度对齐的文本表。中文一个字占两列。"""
    def width(s: str) -> int:
        return sum(2 if ord(c) > 0x2E7F else 1 for c in s)

    widths = [max(width(s) for s in col) + 2 for col in zip(header, *rows)]
    return "\n".join("".join(s + " " * (w - width(s)) for s, w in zip(row, widths))
                     for row in [header, *rows])


def format_session_table(traces: list[dict[str, Any]]) -> str:
    """连续会话的耗时表，单位 ms。每行是一轮；被打断的轮次标「打断」和停播耗时。"""
    cols = SESSION_SEGMENTS + [SESSION_E2E, SESSION_FROM_SPEECH, SESSION_WHOLE]
    header = ["轮次", "提问字数"] + [c[0] for c in cols] + ["打断响应", "清掉音频s"]

    def row(t: dict[str, Any]) -> list[str]:
        cells = [str(t["turn"]), str(t.get("n_user_chars", "-"))]
        for _, a, b in cols:
            v = segment_ms(t, a, b)
            cells.append("-" if v is None else f"{v:.0f}")
        info = t.get("interrupt")
        if info:
            cells.append(f"{info['stop_ms']:.0f}" if TraceEvent.PLAY_STOP in t.get("events_ms", {}) else "未出声")
            cells.append(f"{info['dropped_sec']:.1f}")
        else:
            cells += ["-", "-"]
        return cells

    rows = [row(t) for t in traces]
    means = ["均值", ""]
    for i in range(2, len(header)):
        vals = [float(r[i]) for r in rows if r[i] not in ("-", "未出声")]
        means.append(f"{sum(vals) / len(vals):.0f}" if vals else "-")
    rows.append(means)
    return render_table(header, rows)
