r"""埋点：每一轮对话记录一条时间线。

所有时间点都用 time.perf_counter()（单调时钟），不受系统时间跳变影响。
事件名第一次出现时记下，之后只累加次数。

一轮的时间线（W1，没有 VAD，一段音频放完 = 说完了）：

  turn_start     frame_first ... frame_last                        turn_end
  |--------------|============|                                      |
  采集：按实时速度把帧放进上行队列        说完了
                    \        \      STT 逐帧解码
                     asr_partial_first ... up_eof ... asr_final
                                                     \   LLM 流式生成
                                                      llm_first_token ... llm_last_token
                                                      切句：sentence_first ... sentence_last
                                                      TTS：tts_first_audio ... tts_last_audio
                                                      下行队列 -> play_first ... play_last
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def now() -> float:
    return time.perf_counter()


# 分段耗时表：(显示名, 起点事件, 终点事件)
SEGMENTS = [
    ("ASR首字", "frame_first", "asr_partial_first"),
    ("上行尾包排队", "frame_last", "up_eof"),
    ("ASR最终", "frame_last", "asr_final"),
    ("LLM首token", "asr_final", "llm_first_token"),
    ("切句等待", "llm_first_token", "sentence_first"),
    ("TTS首包", "sentence_first", "tts_first_audio"),
    ("下行排队", "tts_first_audio", "play_first"),
]
END_TO_END = ("端到端", "frame_last", "play_first")       # 说完 -> 听到第一个字
WHOLE = ("全程", "frame_last", "play_last")             # 说完 -> 回复读完


def _ms(x: float) -> float:
    return round(x * 1000, 1)


class TurnTrace:
    """一轮对话的时间线。"""

    def __init__(self, turn_id: int):
        self.turn_id = turn_id
        self.wall_time = datetime.now().isoformat(timespec="seconds")
        self.events: dict[str, float] = {}      # 事件名 -> perf_counter（第一次出现）
        self.counts: dict[str, int] = {}        # 事件名 -> 出现次数
        self.text: dict[str, Any] = {}          # 要写进日志的文本信息
        self._waits: dict[str, list[float]] = {}  # 队列名 -> 每个元素的排队秒数
        self._busy: dict[str, float] = {}       # 阶段名 -> 累计处理秒数

    def mark(self, name: str) -> None:
        """记一个事件。第一次出现时记时间，之后只加次数。"""
        t = now()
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
        base = self.events["turn_start"]
        return {
            "turn": self.turn_id,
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


def format_table(traces: list[dict[str, Any]]) -> str:
    """把若干轮的时间线画成分段耗时表，单位 ms。"""
    cols = SEGMENTS + [END_TO_END, WHOLE]
    header = ["轮次", "提问字数"] + [c[0] for c in cols] + ["下行排队峰值"]

    def row(t: dict[str, Any]) -> list[str]:
        cells = [str(t["turn"]), str(t.get("n_user_chars", "-"))]
        for _, a, b in cols:
            v = segment_ms(t, a, b)
            cells.append("-" if v is None else f"{v:.0f}")
        down = t.get("queue_wait_ms", {}).get("down", {}).get("max")
        cells.append("-" if down is None else f"{down:.0f}")
        return cells

    rows = [row(t) for t in traces]
    # 均值行：只对该列有数字的轮次求平均
    means = ["均值", ""]
    for i in range(2, len(header)):
        vals = [float(r[i]) for r in rows if r[i] != "-"]
        means.append(f"{sum(vals) / len(vals):.0f}" if vals else "-")
    rows.append(means)

    # 中文一个字占两列宽，按显示宽度对齐
    def disp(s: str) -> int:
        return sum(2 if ord(c) > 0x2E7F else 1 for c in s)

    widths = [max(disp(s) for s in col) + 2 for col in zip(header, *rows)]
    return "\n".join("".join(s + " " * (w - disp(s)) for s, w in zip(r, widths))
                     for r in [header, *rows])


# ---------------------------------------------------------------- W2：连续会话
# 一轮从用户开口算起。「说完了」由端点检测判定，不再由文件结束决定。
#
#   speech_start ... asr_partial_first ... speech_stop ... endpoint ... asr_final ... play_first
#   用户开口          第一个 partial        最后一帧语音    判说完      ASR 收尾      听到第一个字
#
# 开了二次识别（--asr-2pass）时，endpoint 和 asr_final 之间多一个 asr_2pass，
# 「ASR最终」这一列包含第二遍的耗时（trace 里的 asr_2pass_ms 是它单独的耗时）。
#
# 「端到端」从 endpoint 起算，和 W1 的 frame_last → play_first 同口径，可以直接和 W1 的 1304ms 比。
# 「说完起」从真实说完的最后一帧起算 = 端到端 + 端点等待，是用户实际感受到的延迟。
SESSION_SEGMENTS = [
    ("首字延迟", "speech_start", "asr_partial_first"),
    ("端点等待", "speech_stop", "endpoint"),
    ("ASR最终", "endpoint", "asr_final"),
    ("LLM首token", "asr_final", "llm_first_token"),
    ("切句等待", "llm_first_token", "sentence_first"),
    ("TTS首包", "sentence_first", "tts_first_audio"),
    ("下行排队", "tts_first_audio", "play_first"),
]
SESSION_E2E = ("端到端", "endpoint", "play_first")
SESSION_FROM_SPEECH = ("说完起", "speech_stop", "play_first")
SESSION_WHOLE = ("全程", "endpoint", "play_last")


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
            cells.append(f"{info['stop_ms']:.0f}" if "play_stop" in t.get("events_ms", {}) else "未出声")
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

    def disp(s: str) -> int:
        return sum(2 if ord(c) > 0x2E7F else 1 for c in s)

    widths = [max(disp(s) for s in col) + 2 for col in zip(header, *rows)]
    return "\n".join("".join(s + " " * (w - disp(s)) for s, w in zip(r, widths))
                     for r in [header, *rows])
