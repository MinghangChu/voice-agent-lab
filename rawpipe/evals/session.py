"""评测集与跑数：W2 的端点集、打断集、回声对照组。

全部是脚本模拟（本机没有声卡）：

- 端点集：30 句合成音，句间拼 2 秒静音，其中 11 句在句中插一段停顿
- 打断集：10 例，助手回答播出若干秒后，往「麦克风」里注入一句插话
- 回声对照组：只放回声、不插话，看会不会自己打断自己

判定的参照（oracle）：用 Silero 离线把整段音频过一遍，得到每一句真实的开口和说完时刻。
oracle 和线上用的参数无关。
"""

import json
from collections import defaultdict
from pathlib import Path

from ..audio.format import (
    FRAME_SEC,
    PLAY_FRAME_SEC,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    iter_frames,
    read_wav_16k_mono,
    write_wav,
)
from ..audio.sim import SimMic, silence
from ..audio.sinks import FileSink
from ..core import model_dirs
from ..core.config import SessionConfig
from ..core.tracing import TraceEvent, TraceWriter, format_session_table, now
from ..dialog.session import EventKind, run_session
from ..endpointing.detector import Endpointer
from ..endpointing.vad import SileroVAD
from ..services.factory import Services
from .common import (
    active_range,
    lead_silence,
    level_in_speech,
    mean,
    oracle_segments,
    save_json,
    use_voice,
    utterance_pcm,
)
from .metrics import cer

# 用户用的音色。助手默认是 zf_xiaoxiao，两者要分开，听文件时才分得清谁在说
USER_VOICES = ["zm_yunxi", "zm_yunxia", "zm_yunjian", "zm_yunyang", "zf_xiaobei", "zf_xiaoyi"]
ASSISTANT_VOICE = "zf_xiaoxiao"

# 端点集 30 句。「|」表示在这里插一段句中停顿（合成两段，中间拼静音）
ENDPOINT_SET = [
    ("你好，请用一句话介绍一下你自己。", None),
    ("帮我查一下，明天的天气怎么样。", None),
    ("我想问一下|退货需要多少天到账。", 0.4),
    ("今天几号。", None),
    ("请帮我总结一下语音助手的主要功能。", None),
    ("我的订单|什么时候能到。", 0.3),
    ("那全双工是什么意思。", None),
    ("麻烦帮我订一个|明天早上八点的闹钟。", 0.2),
    ("端到端语音模型和级联方案相比，最大的区别是什么。", None),
    ("谢谢你。", None),
    ("我想知道|怎么修改收货地址。", 0.5),
    ("请用三句话介绍一下北京。", None),
    ("嗯|我想咨询一下流量套餐怎么办理。", 0.3),
    ("语音识别的字错误率|是怎么算的。", 0.4),
    ("帮我把这句话翻译成英文。", None),
    ("等等|我先想一下|然后再告诉你。", 0.25),
    ("请推荐几本适合入门的书。", None),
    ("现在是几点。", None),
    ("如果我对服务不满意|应该怎么投诉。", 0.45),
    ("你能听懂方言吗。", None),
    ("请解释一下什么是打断，|以及它有什么用。", 0.35),
    ("帮我查一下明天去上海的高铁票。", None),
    ("这个|那个|我还没想好问什么。", 0.3),
    ("静音检测的阈值一般设多少比较合适。", None),
    ("再见。", None),
    ("请帮我念一下今天的新闻标题。", None),
    ("我想取消昨天下的订单，可以吗。", None),
    ("自然语言处理主要有哪些研究方向。", None),
    ("请再说一遍。", None),
    ("那如果网络不好|语音对话还能正常进行吗。", 0.3),
]

# 打断集 10 例：(第一句提问, 插话内容, 回答播出多少秒之后插话)
BARGEIN_SET = [
    ("请介绍一下语音助手是怎么工作的。", "等等，先告诉我现在几点。", 0.3),
    ("端到端语音模型有什么优点。", "打断一下，帮我查一下明天的天气。", 0.8),
    ("语音识别一般包括哪些步骤。", "停一下，我想问的是语音合成。", 1.2),
    ("请详细说说什么是全双工。", "等一等，先帮我订个明早八点的闹钟。", 1.6),
    ("大模型在语音助手里起什么作用。", "不好意思，我先问一下怎么退货。", 2.0),
    ("自然语言处理有哪些常见的任务。", "先别说了，帮我看看订单到哪里了。", 2.4),
    ("请介绍一下流式识别和离线识别的区别。", "停一下，你支持哪些语言。", 2.8),
    ("怎样降低语音对话的延迟。", "打断一下，你能听懂英文吗。", 3.2),
    ("请简单介绍一下语音合成的原理。", "等一下，帮我念一下今天的日期。", 3.6),
    ("智能音箱是怎么被唤醒的。", "先停一下，帮我翻译一句话。", 4.0),
]


# ---------------------------------------------------------------- 端点集

def make_endpoint_set(root: Path, out: Path) -> dict:
    """生成端点集：30 个单句 WAV、一条拼好的长音频 session.wav、oracle。"""
    from ..services.tts import SherpaTTS

    tts = SherpaTTS(root / model_dirs.TTS_SHERPA, speaker=ASSISTANT_VOICE)
    out.mkdir(parents=True, exist_ok=True)
    lead = gap = 2.0                       # 句首留 2 秒，句间隔 2 秒
    session = bytearray(silence(lead))
    utterances = []
    t = lead
    for i, (text, pause) in enumerate(ENDPOINT_SET, 1):
        use_voice(tts, USER_VOICES[(i - 1) % len(USER_VOICES)])
        pcm = utterance_pcm(tts, text, pause)
        write_wav(out / f"e{i:02d}.wav", pcm)
        dur = len(pcm) / (SAMPLE_WIDTH * SAMPLE_RATE)
        utterances.append({
            "file": f"e{i:02d}.wav", "text": text.replace("|", ""), "has_pause": pause is not None,
            "pause_sec": pause, "speaker": USER_VOICES[(i - 1) % len(USER_VOICES)],
            "start": round(t, 3), "end": round(t + dur, 3),
            "clip_speech": oracle_segments(root / model_dirs.VAD / "model.onnx", pcm),   # 这一句自己里面的语音段
        })
        session += pcm
        t += dur
        session += silence(gap)
        t += gap
    write_wav(out / "session.wav", bytes(session))

    ds = {"utterances": utterances, "seconds": round(t, 3),
          "speech": oracle_segments(root / model_dirs.VAD / "model.onnx", bytes(session))}
    for u in ds["utterances"]:             # 每一句真实的开口、说完时刻
        segs = [s for s in ds["speech"] if s[1] > u["start"] - 0.05 and s[0] < u["end"] + 0.3]
        u["speech_start"], u["speech_end"] = (round(segs[0][0], 3), round(segs[-1][1], 3)) if segs else (None, None)
    save_json(out / "endpoint_set.json", ds)
    return ds


def load_endpoint_set(set_dir: Path) -> dict:
    return json.loads((set_dir / "endpoint_set.json").read_text(encoding="utf-8"))


def prompt_source_for(services: Services):
    """级联路线取静态提示词；单工端到端路线没有文本提示词。"""
    return services.cascade.require_prompt_source() if services.cascade is not None else None


def simulate_endpoint(pcm: bytes, vad, min_speech_sec: float, min_silence_sec: float) -> tuple[list, list]:
    """离线过一遍 VAD + 端点检测（不跑识别和回复，也没有回声）。

    返回 (每次开口的时刻, 每次判说完的时刻)，单位秒。判说完的时刻是检测器触发的那一帧，
    不是用户真的停下的那一帧。
    """
    ep = Endpointer(min_speech_sec, min_silence_sec)
    vad.reset()
    starts, ends = [], []
    for i, f in enumerate(iter_frames(pcm)):
        for name, at in ep.feed(vad.feed(f)):
            starts.append(round(at * FRAME_SEC, 3)) if name == "speech_start" else ends.append(round(i * FRAME_SEC, 3))
    return starts, ends


def score_endpoint(starts: list, ends: list, ds: dict) -> dict:
    """按 oracle 给一次运行打分。

    截断      某一句的端点早于它真实的说完时刻 0.1 秒以上（端点落在了句中停顿里）
    误触发    speech_start 的前后 0.3 秒内 oracle 里没有语音
    截断率    截断的句数 / 总句数
    误断率    误触发次数 / 静音区间数（静音区间数 = oracle 语音段数 + 1）
    端点延迟  真实说完 → 判说完（只统计没被截断的句子）
    """
    speech = ds["speech"]
    false = [s for s in starts if not any(a - 0.3 <= s <= b + 0.3 for a, b in speech)]
    truncated, missed, latency, onset = [], [], [], []
    for u in ds["utterances"]:
        hits = [(s, e) for s, e in zip(starts, ends) if u["start"] - 0.1 <= s <= u["end"] + 0.3]
        if not hits:
            missed.append(u["file"])
            continue
        s, e = hits[0]
        onset.append((s - u["speech_start"]) * 1000)
        if e < u["speech_end"] - 0.1:
            truncated.append(u["file"])
        else:
            latency.append((e - u["speech_end"]) * 1000)
    n, n_silence = len(ds["utterances"]), len(speech) + 1
    return {
        "n": n, "truncated": truncated, "truncation_rate": len(truncated) / n,
        "false_triggers": len(false), "n_silence": n_silence, "false_rate": len(false) / n_silence,
        "missed": missed,
        "ep_latency_ms": mean(latency), "onset_delay_ms": mean(onset),
    }


def sweep_endpoint(pcm: bytes, model_path: Path, ds: dict, silences=(0.3, 0.5, 0.6, 0.7, 0.8),
                   thresholds=(0.4, 0.5, 0.6)) -> list[dict]:
    """离线扫参：min_silence × 阈值，每个组合算一遍截断率、误断率、端点延迟。不含回声和播放。"""
    rows = []
    for th in thresholds:
        for ms in silences:
            starts, ends = simulate_endpoint(pcm, SileroVAD(model_path, threshold=th), 0.12, ms)
            score = score_endpoint(starts, ends, ds)
            rows.append({"threshold": th, "min_silence": ms, **{k: score[k] for k in (
                "truncation_rate", "false_rate", "ep_latency_ms", "onset_delay_ms", "truncated", "missed")}})
    return rows


async def eval_endpoint(services: Services, config: SessionConfig, set_dir: Path, out: Path, *,
                        echo_db: float | None = -30.0, gap: float = 2.0) -> dict:
    """用真模型跑完 30 句：识别、回复、回声模拟都在，最后按 oracle 打分。

    用户不是一口气把 30 句说完的：每一句的回复播完（或者没出声就结束）之后，隔 gap 秒再说下一句。
    否则下一句会落在上一句的回复播放中，变成打断，测的就不是端点了。
    每一句真实开口、说完的时刻取自它自己那一段音频的 oracle（clip_speech）。
    """
    ds = load_endpoint_set(set_dir)
    clips = [read_wav_16k_mono(set_dir / u["file"]) for u in ds["utterances"]]
    lead = 0.5
    mic = SimMic(silence(lead) + clips[0], total_sec=900, echo_db=echo_db)
    sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)

    state = {"next": 1, "armed": False, "scheduled_at": None, "utterances": [], "speech": []}

    def place(i: int, start: float) -> None:      # 记下第 i 句在麦克风时间轴上的位置
        u = ds["utterances"][i]
        segs = [[round(start + a, 3), round(start + b, 3)] for a, b in u["clip_speech"]]
        state["speech"] += segs
        state["utterances"].append({**u, "start": round(start, 3), "end": round(start + len(clips[i]) / (SAMPLE_RATE * SAMPLE_WIDTH), 3),
                                    "speech_start": segs[0][0], "speech_end": segs[-1][1]})

    place(0, lead)

    def on_event(kind: str, trace) -> None:
        if kind == EventKind.SPEECH_START:
            # 排定的那句真的开始了，才重新武装。在它开始之前的开口（误触发）不算
            if state["scheduled_at"] is not None and now() - mic.t0 >= state["scheduled_at"]:
                state["armed"] = False
        elif kind in (EventKind.PLAY_DONE, EventKind.UTTERANCE_END_EMPTY, EventKind.NO_AUDIO) and not state["armed"]:
            state["armed"] = True                 # 这一句的轮次结束了：排下一句，或者收工
            i = state["next"]
            if i < len(clips):
                start = mic.say(clips[i], delay_sec=gap)
                place(i, start)                      # 记下它在麦克风时间轴上的位置
                state["scheduled_at"] = start
                state["next"] = i + 1
            else:
                mic.stopped = True

    records = await run_session(mic, sink, services, config, prompt_source=prompt_source_for(services),
                                on_event=on_event)

    writer = TraceWriter(out / "trace.jsonl")
    for r in records:
        writer.write(r)
    writer.close()
    write_wav(out / "mic.wav", mic.heard_pcm)
    dynamic = {"utterances": state["utterances"], "speech": state["speech"]}

    starts = [r.events[TraceEvent.SPEECH_START] - mic.t0 for r in records if TraceEvent.SPEECH_START in r.events]
    ends = [r.events[TraceEvent.ENDPOINT] - mic.t0 for r in records if TraceEvent.ENDPOINT in r.events]
    score = score_endpoint(starts, ends, dynamic)
    score.update({
        "min_silence": config.min_silence_sec, "echo_db": echo_db, "turns": len(records),
        "self_interrupts": sum(1 for r in records if TraceEvent.BARGE_IN in r.events),
        "user_dbfs": round(level_in_speech(mic.user, state["speech"]), 1),
        "echo_dbfs": round(level_in_speech(mic.room, active_range(mic.room)), 1),
        "table": format_session_table([r.to_dict() for r in records]),
    })
    save_json(out / "score.json", {k: v for k, v in score.items() if k != "table"})
    save_json(out / "layout.json", dynamic)
    return score


# ---------------------------------------------------------------- 打断集

def make_bargein_set(root: Path, out: Path) -> list[dict]:
    """生成打断集：每例一句提问、一句插话。同一个例子里两句话是同一个音色（都是用户说的）。"""
    from ..services.tts import SherpaTTS

    tts = SherpaTTS(root / model_dirs.TTS_SHERPA, speaker=ASSISTANT_VOICE)
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, (question, interrupt, offset) in enumerate(BARGEIN_SET, 1):
        voice = USER_VOICES[(i - 1) % len(USER_VOICES)]
        use_voice(tts, voice)
        write_wav(out / f"q{i}.wav", utterance_pcm(tts, question, None))
        write_wav(out / f"i{i}.wav", utterance_pcm(tts, interrupt, None))
        cases.append({"id": i, "question": question, "question_file": f"q{i}.wav",
                      "interrupt": interrupt, "interrupt_file": f"i{i}.wav",
                      "offset": offset, "speaker": voice})
    save_json(out / "bargein_set.json", cases)
    return cases


def load_bargein_set(set_dir: Path) -> list[dict]:
    return json.loads((set_dir / "bargein_set.json").read_text(encoding="utf-8"))


async def run_bargein_case(services: Services, config: SessionConfig, case: dict, set_dir: Path, out: Path, *,
                           echo_db: float | None = -30.0) -> dict:
    """跑一例：用户提问 → 助手回答播出 offset 秒 → 用户插话。

    成功要同时满足四条：停得快（≤500ms）、停得干净（新回复播出的帧数等于产出的帧数）、
    听得清（插话的识别字错误率 ≤20%）、接得上（新回复完整播完）。
    """
    out.mkdir(parents=True, exist_ok=True)
    question = read_wav_16k_mono(set_dir / case["question_file"])
    interrupt = read_wav_16k_mono(set_dir / case["interrupt_file"])
    lead = lead_silence(interrupt)             # 合成的插话音频开头有一段静音，用户不是从第一个采样点开始说话的
    mic = SimMic(silence(0.5) + question, total_sec=90, echo_db=echo_db)
    sink = FileSink(out / f"reply_{case['id']}.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)
    counts: dict[str, int] = defaultdict(int)
    said_at = [None]                           # 插话的语音真正进入麦克风的时刻

    def on_event(kind: str, trace) -> None:
        counts[kind] += 1
        if kind == EventKind.PLAY_FIRST and counts[EventKind.PLAY_FIRST] == 1:
            said_at[0] = now() + case["offset"] + lead  # 从语音真正开始的那一刻起算
            mic.say(interrupt, delay_sec=case["offset"])
        elif kind == EventKind.PLAY_DONE:
            # 发生过打断：这是新回复播完；没发生过：旧回复播完。两种情况本例都可以结束了
            mic.stopped = True

    records = await run_session(mic, sink, services, config, prompt_source=prompt_source_for(services),
                                on_event=on_event)
    writer = TraceWriter(out / f"trace_{case['id']}.jsonl")
    for r in records:
        writer.write(r)
    writer.close()

    res: dict = {"id": case["id"], "offset": case["offset"], "success": False, "fail": []}
    hit = next((i for i, r in enumerate(records) if TraceEvent.BARGE_IN in r.events), None)
    if hit is None:
        if records and TraceEvent.PLAY_LAST in records[0].events and records[0].events[TraceEvent.PLAY_LAST] < said_at[0]:
            res["invalid"] = True
            res["played_sec"] = round(records[0].text.get("frames_played", 0) * PLAY_FRAME_SEC, 1)
            res["fail"].append(f"无效：回答只播了 {res['played_sec']}s 就结束了，插话排在 {case['offset']}s")
        else:
            res["fail"].append("插话没有引起打断")
        return res
    old = records[hit]
    new = records[hit + 1] if hit + 1 < len(records) else None
    t_barge = old.events[TraceEvent.BARGE_IN]
    info = old.text["interrupt"]
    res.update({"interrupted": True, "dropped_sec": info["dropped_sec"], "llm_pending": info["llm_pending"],
                "lead_ms": round(lead * 1000)})
    res["detect_ms"] = round((t_barge - said_at[0]) * 1000)      # 语音开始 → VAD 判开口（含 0.3s 防抖）

    if TraceEvent.PLAY_STOP in old.events:
        res["stop_ms"] = round((old.events[TraceEvent.PLAY_STOP] - said_at[0]) * 1000)   # 语音开始 → 停播
        if res["stop_ms"] > 500:
            res["fail"].append(f"停得慢 {res['stop_ms']}ms")
    else:
        res["fail"].append("没有在播放中打断")

    def stop_ms(ends: list[float], pending: bool) -> int | None:
        after = [t for t in ends if t >= t_barge]
        return round((min(after) - t_barge) * 1000) if pending and after else None

    cascade = services.cascade
    res["llm_stop_ms"] = (stop_ms(cascade.llm.generate_ends, info["llm_pending"])
                          if cascade is not None else None)
    res["tts_pending"] = info.get("tts_pending", TraceEvent.TTS_STOP in old.events)
    res["tts_stop_ms"] = (stop_ms(cascade.tts.generate_ends, res["tts_pending"])
                          if cascade is not None else None)

    if new is None:
        res["fail"].append("插话之后没有新的回复")
        return res
    res["asr_text"] = new.text.get("asr_text")
    res["cer"] = round(cer(case["interrupt"], res["asr_text"]), 3) if res["asr_text"] is not None else None
    res["completed"] = TraceEvent.PLAY_LAST in new.events
    # 新问题的首个 partial；判说完到新回复出声。路线 2 没有 partial。
    res["new_partial_ms"] = (round((new.events[TraceEvent.ASR_PARTIAL_FIRST]
                                    - new.events[TraceEvent.SPEECH_START]) * 1000)
                             if TraceEvent.ASR_PARTIAL_FIRST in new.events else None)
    res["new_e2e_ms"] = (round((new.events[TraceEvent.PLAY_FIRST] - new.events[TraceEvent.ENDPOINT]) * 1000)
                         if TraceEvent.PLAY_FIRST in new.events and TraceEvent.ENDPOINT in new.events else None)
    played, produced = new.text.get("frames_played", 0), new.text.get("frames_produced", -1)
    res["clean"] = played == produced
    res["played_sec"] = round(played * PLAY_FRAME_SEC, 2)
    if res["cer"] is not None and res["cer"] > 0.2:
        res["fail"].append(f"听不清 字错误率 {res['cer']:.0%}")
    if not res["clean"]:
        res["fail"].append(f"停得不干净 播出 {played} 帧 / 产出 {produced} 帧")
    if not res["completed"]:
        res["fail"].append("新回复没有播完")
    res["success"] = not res["fail"]
    return res


# ---------------------------------------------------------------- 回声对照组

async def run_echo_control(services: Services, config: SessionConfig, question_pcm: bytes, out: Path, *,
                           echo_db: float | None) -> dict:
    """只放回声、用户不插话。出现 barge_in 就是一次自打断。"""
    out.mkdir(parents=True, exist_ok=True)
    mic = SimMic(silence(0.5) + question_pcm, total_sec=90, echo_db=echo_db)
    sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)
    counts: dict[str, int] = defaultdict(int)

    def on_event(kind: str, trace) -> None:
        counts[kind] += 1
        if kind == "play_done":
            mic.stopped = True

    records = await run_session(mic, sink, services, config, prompt_source=prompt_source_for(services),
                                on_event=on_event)
    return {
        "echo_db": echo_db,
        "self_interrupted": any(TraceEvent.BARGE_IN in r.events for r in records),
        "turns": len(records),
        "reply_sec": round(records[0].text.get("frames_played", 0) * PLAY_FRAME_SEC, 2) if records else 0,
        "completed": bool(records) and TraceEvent.PLAY_LAST in records[0].events,
        "user_dbfs": round(level_in_speech(mic.user, active_range(mic.user)), 1),
        "echo_dbfs": round(level_in_speech(mic.room, active_range(mic.room)), 1),
        "guard": config.guard.model_dump(),
    }
