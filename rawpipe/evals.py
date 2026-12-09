"""评测集与跑数：W2 的端点集、打断集、回声对照组，以及 ASR 评测集（CER / WER）。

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

import numpy as np

from .audio import FRAME_SEC, SAMPLE_RATE, WaveWriter, iter_frames, read_wav_16k_mono, resample
from .checks import cer, wer
from .endpoint import Endpointer, segments_from_flags
from .session import BargeGuard, run_session
from .sinks import FileSink
from .sim import SimMic, silence
from .tracing import TraceWriter, format_session_table, now
from .tts import KOKORO_ZH_SPEAKERS
from .vad import SileroVAD, db_to_gain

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


# ---------------------------------------------------------------- 小工具

def synth_16k(tts, text: str) -> bytes:
    """用 kokoro 合成一句话，转成 16k 单声道 16bit。"""
    pcm = tts.synth_sync(text)
    x = np.frombuffer(pcm, np.int16)
    return np.round(resample(x, tts.sample_rate, SAMPLE_RATE)).astype(np.int16).tobytes()


def use_voice(tts, name: str) -> None:
    if hasattr(tts, "set_speaker"):
        tts.set_speaker(name)
    else:
        tts.sid = KOKORO_ZH_SPEAKERS[name]


def trim_silence(pcm: bytes, floor_db: float = -45.0, keep_sec: float = 0.03) -> bytes:
    """裁掉一段音频首尾的静音，两头各留 keep_sec。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    loud = np.flatnonzero(np.abs(x) > db_to_gain(floor_db))
    if not len(loud):
        return pcm
    keep = int(keep_sec * SAMPLE_RATE)
    a, b = max(0, loud[0] - keep), min(len(x), loud[-1] + 1 + keep)
    return pcm[a * 2:b * 2]


def utterance_pcm(tts, text: str, pause: float | None) -> bytes:
    """合成一句。「|」处分成几段分别合成，中间拼 pause 秒静音。

    每段合成出来的音频首尾各带约 0.1 秒静音，不裁掉的话实际停顿会比 pause 长出 0.15–0.35 秒，
    标签就和事实对不上了。所以拼接之前先裁掉每段首尾的静音。
    """
    parts = text.split("|")
    tracks = []
    for j, part in enumerate(parts):
        clip = synth_16k(tts, part)
        tracks.append(trim_silence(clip) if len(parts) > 1 else clip)
        if j < len(parts) - 1:
            tracks.append(silence(pause))
    return b"".join(tracks)


def dbfs(pcm: bytes) -> float:
    """一段 16bit PCM 的 RMS，单位 dBFS。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float64) / 32768.0
    return 20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9) if len(x) else -180.0


def level_in_speech(buf: np.ndarray, segs: list[list[float]]) -> float:
    """一条声轨在指定的那几段时间里的电平。"""
    picked = np.concatenate([buf[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)] for a, b in segs]) if segs else buf[:0]
    return dbfs(picked.astype(np.int16).tobytes())


def lead_silence(pcm: bytes) -> float:
    """一段音频开头有多长的静音（到第一个高于 -45dBFS 的采样点）。"""
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
    loud = np.flatnonzero(np.abs(x) > db_to_gain(-45.0))
    return loud[0] / SAMPLE_RATE if len(loud) else 0.0


def active_range(buf: np.ndarray) -> list[list[float]]:
    """一条声轨里有信号的时间范围 [[起点秒, 终点秒]]；全是 0 就返回空。"""
    idx = np.flatnonzero(buf)
    return [[idx[0] / SAMPLE_RATE, (idx[-1] + 1) / SAMPLE_RATE]] if len(idx) else []


def write_wav(path: Path, pcm: bytes, rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = WaveWriter(path, rate)
    w.write(pcm)
    w.close()


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mean(xs: list) -> float | None:
    return float(np.mean(xs)) if len(xs) else None


# ---------------------------------------------------------------- oracle

def oracle_segments(model_path: Path, pcm: bytes) -> list[list[float]]:
    """离线跑一遍 Silero，得到「哪里真的有人声」：[[起点秒, 终点秒], ...]。

    间隔小于 0.1 秒的段合并成一段（Silero 在句内的小停顿处会抖一下）。
    """
    vad = SileroVAD(model_path)
    flags = [vad.feed(f) for f in iter_frames(pcm)]
    merged: list[list[float]] = []
    for a, b in segments_from_flags(flags):
        if merged and a - merged[-1][1] < 0.1:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


# ---------------------------------------------------------------- 端点集

def make_endpoint_set(root: Path, out: Path) -> dict:
    """生成端点集：30 个单句 WAV、一条拼好的长音频 session.wav、oracle。"""
    from .tts import SherpaTTS

    tts = SherpaTTS(root / "tts-kokoro-multi-lang-v1_0", speaker=ASSISTANT_VOICE)
    out.mkdir(parents=True, exist_ok=True)
    lead = gap = 2.0                       # 句首留 2 秒，句间隔 2 秒
    session = bytearray(silence(lead))
    utterances = []
    t = lead
    for i, (text, pause) in enumerate(ENDPOINT_SET, 1):
        use_voice(tts, USER_VOICES[(i - 1) % len(USER_VOICES)])
        pcm = utterance_pcm(tts, text, pause)
        write_wav(out / f"e{i:02d}.wav", pcm)
        dur = len(pcm) / 2 / SAMPLE_RATE
        utterances.append({
            "file": f"e{i:02d}.wav", "text": text.replace("|", ""), "has_pause": pause is not None,
            "pause_sec": pause, "speaker": USER_VOICES[(i - 1) % len(USER_VOICES)],
            "start": round(t, 3), "end": round(t + dur, 3),
            "clip_speech": oracle_segments(root / "vad-silero" / "model.onnx", pcm),   # 这一句自己里面的语音段
        })
        session += pcm
        t += dur
        session += silence(gap)
        t += gap
    write_wav(out / "session.wav", bytes(session))

    ds = {"utterances": utterances, "seconds": round(t, 3),
          "speech": oracle_segments(root / "vad-silero" / "model.onnx", bytes(session))}
    for u in ds["utterances"]:             # 每一句真实的开口、说完时刻
        segs = [s for s in ds["speech"] if s[1] > u["start"] - 0.05 and s[0] < u["end"] + 0.3]
        u["speech_start"], u["speech_end"] = (round(segs[0][0], 3), round(segs[-1][1], 3)) if segs else (None, None)
    save_json(out / "endpoint_set.json", ds)
    return ds


def load_endpoint_set(set_dir: Path) -> dict:
    return json.loads((set_dir / "endpoint_set.json").read_text(encoding="utf-8"))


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


async def eval_endpoint(stt, llm, tts, vad, set_dir: Path, out: Path, *, min_silence: float = 2.0,
                        min_speech: float = 0.12, echo_db: float | None = -30.0, guard=None,
                        entity_hold: bool = True, entity_silence_sec: float = 3.0,
                        split_kwargs: dict | None = None, gap: float = 2.0,
                        eot=None, eot_policy=None, two_pass=None, lang: str = "zh") -> dict:
    """用真模型跑完 30 句：识别、回复、回声模拟都在，最后按 oracle 打分。

    用户不是一口气把 30 句说完的：每一句的回复播完（或者没出声就结束）之后，隔 gap 秒再说下一句。
    否则下一句会落在上一句的回复播放中，变成打断，测的就不是端点了。
    每一句真实开口、说完的时刻取自它自己那一段音频的 oracle（clip_speech）。
    """
    ds = load_endpoint_set(set_dir)
    clips = [read_wav_16k_mono(set_dir / u["file"]) for u in ds["utterances"]]
    lead = 0.5
    mic = SimMic(silence(lead) + clips[0], total_sec=900, echo_db=echo_db)
    sink = FileSink(out / "reply.wav", tts.sample_rate, realtime=True, on_play=mic.heard)

    state = {"next": 1, "armed": False, "scheduled_at": None, "utterances": [], "speech": []}

    def place(i: int, start: float) -> None:      # 记下第 i 句在麦克风时间轴上的位置
        u = ds["utterances"][i]
        segs = [[round(start + a, 3), round(start + b, 3)] for a, b in u["clip_speech"]]
        state["speech"] += segs
        state["utterances"].append({**u, "start": round(start, 3), "end": round(start + len(clips[i]) / 32000, 3),
                                    "speech_start": segs[0][0], "speech_end": segs[-1][1]})

    place(0, lead)

    def on_event(kind: str, trace) -> None:
        if kind == "speech_start":
            # 排定的那句真的开始了，才重新武装。在它开始之前的开口（误触发）不算
            if state["scheduled_at"] is not None and now() - mic.t0 >= state["scheduled_at"]:
                state["armed"] = False
        elif kind in ("play_done", "utterance_end_empty", "no_audio") and not state["armed"]:
            state["armed"] = True                 # 这一句的轮次结束了：排下一句，或者收工
            i = state["next"]
            if i < len(clips):
                start = mic.say(clips[i], delay_sec=gap)
                place(i, start)                      # 记下它在麦克风时间轴上的位置
                state["scheduled_at"] = start
                state["next"] = i + 1
            else:
                mic.stopped = True

    records = await run_session(mic, stt, llm, tts, sink, vad, split_kwargs=split_kwargs,
                                min_speech_sec=min_speech, min_silence_sec=min_silence, guard=guard,
                                entity_hold=entity_hold, entity_silence_sec=entity_silence_sec,
                                eot=eot, eot_policy=eot_policy, two_pass=two_pass, lang=lang,
                                on_event=on_event)

    writer = TraceWriter(out / "trace.jsonl")
    for r in records:
        writer.write(r)
    writer.close()
    write_wav(out / "mic.wav", mic.heard_pcm)
    dynamic = {"utterances": state["utterances"], "speech": state["speech"]}

    starts = [r.events["speech_start"] - mic.t0 for r in records if "speech_start" in r.events]
    ends = [r.events["endpoint"] - mic.t0 for r in records if "endpoint" in r.events]
    score = score_endpoint(starts, ends, dynamic)
    score.update({
        "min_silence": min_silence, "echo_db": echo_db, "turns": len(records),
        "self_interrupts": sum(1 for r in records if "barge_in" in r.events),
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
    from .tts import SherpaTTS

    tts = SherpaTTS(root / "tts-kokoro-multi-lang-v1_0", speaker=ASSISTANT_VOICE)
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


async def run_bargein_case(stt, llm, tts, vad, case: dict, set_dir: Path, out: Path, *,
                           echo_db: float | None = -30.0, guard=None, min_silence: float = 2.0,
                           min_speech: float = 0.12, entity_hold: bool = True,
                           entity_silence_sec: float = 3.0,
                           split_kwargs: dict | None = None, two_pass=None) -> dict:
    """跑一例：用户提问 → 助手回答播出 offset 秒 → 用户插话。

    成功要同时满足四条：停得快（≤500ms）、停得干净（新回复播出的帧数等于产出的帧数）、
    听得清（插话的识别字错误率 ≤20%）、接得上（新回复完整播完）。
    """
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(llm, "history"):
        llm.history.clear()                    # 每一例是一场独立的对话
    question = read_wav_16k_mono(set_dir / case["question_file"])
    interrupt = read_wav_16k_mono(set_dir / case["interrupt_file"])
    lead = lead_silence(interrupt)             # 合成的插话音频开头有一段静音，用户不是从第一个采样点开始说话的
    mic = SimMic(silence(0.5) + question, total_sec=90, echo_db=echo_db)
    sink = FileSink(out / f"reply_{case['id']}.wav", tts.sample_rate, realtime=True, on_play=mic.heard)
    counts: dict[str, int] = defaultdict(int)
    said_at = [None]                           # 插话的语音真正进入麦克风的时刻

    def on_event(kind: str, trace) -> None:
        counts[kind] += 1
        if kind == "play_first" and counts["play_first"] == 1:
            said_at[0] = now() + case["offset"] + lead  # 从语音真正开始的那一刻起算
            mic.say(interrupt, delay_sec=case["offset"])
        elif kind == "play_done":
            # 发生过打断：这是新回复播完；没发生过：旧回复播完。两种情况本例都可以结束了
            mic.stopped = True

    records = await run_session(mic, stt, llm, tts, sink, vad, split_kwargs=split_kwargs,
                                min_speech_sec=min_speech, min_silence_sec=min_silence, guard=guard,
                                entity_hold=entity_hold, entity_silence_sec=entity_silence_sec,
                                two_pass=two_pass, on_event=on_event)
    writer = TraceWriter(out / f"trace_{case['id']}.jsonl")
    for r in records:
        writer.write(r)
    writer.close()

    res: dict = {"id": case["id"], "offset": case["offset"], "success": False, "fail": []}
    hit = next((i for i, r in enumerate(records) if "barge_in" in r.events), None)
    if hit is None:
        if records and "play_last" in records[0].events and records[0].events["play_last"] < said_at[0]:
            res["invalid"] = True
            res["played_sec"] = round(records[0].text.get("frames_played", 0) * 0.02, 1)
            res["fail"].append(f"无效：回答只播了 {res['played_sec']}s 就结束了，插话排在 {case['offset']}s")
        else:
            res["fail"].append("插话没有引起打断")
        return res
    old = records[hit]
    new = records[hit + 1] if hit + 1 < len(records) else None
    t_barge = old.events["barge_in"]
    info = old.text["interrupt"]
    res.update({"interrupted": True, "dropped_sec": info["dropped_sec"], "llm_pending": info["llm_pending"],
                "lead_ms": round(lead * 1000)})
    res["detect_ms"] = round((t_barge - said_at[0]) * 1000)      # 语音开始 → VAD 判开口（含 0.3s 防抖）

    if "play_stop" in old.events:
        res["stop_ms"] = round((old.events["play_stop"] - said_at[0]) * 1000)   # 语音开始 → 停播
        if res["stop_ms"] > 500:
            res["fail"].append(f"停得慢 {res['stop_ms']}ms")
    else:
        res["fail"].append("没有在播放中打断")

    ends = getattr(llm, "generate_ends", [])
    res["llm_stop_ms"] = round((min(t for t in ends if t >= t_barge) - t_barge) * 1000) if info["llm_pending"] and any(t >= t_barge for t in ends) else None
    ends = getattr(tts, "generate_ends", [])
    res["tts_pending"] = info.get("tts_pending", "tts_stop" in old.events)
    tts_pending = res["tts_pending"]
    res["tts_stop_ms"] = round((min(t for t in ends if t >= t_barge) - t_barge) * 1000) if tts_pending and any(t >= t_barge for t in ends) else None

    if new is None:
        res["fail"].append("插话之后没有新的回复")
        return res
    res["asr_text"] = new.text.get("asr_text", "")
    res["cer"] = round(cer(case["interrupt"], res["asr_text"]), 3)
    res["completed"] = "play_last" in new.events
    res["new_partial_ms"] = round((new.events["asr_partial_first"] - new.events["speech_start"]) * 1000)   # 新问题的首个 partial
    res["new_e2e_ms"] = round((new.events["play_first"] - new.events["endpoint"]) * 1000) if "play_first" in new.events else None
    played, produced = new.text.get("frames_played", 0), new.text.get("frames_produced", -1)
    res["clean"] = played == produced
    res["played_sec"] = round(played * 0.02, 2)
    if res["cer"] > 0.2:
        res["fail"].append(f"听不清 字错误率 {res['cer']:.0%}")
    if not res["clean"]:
        res["fail"].append(f"停得不干净 播出 {played} 帧 / 产出 {produced} 帧")
    if not res["completed"]:
        res["fail"].append("新回复没有播完")
    res["success"] = not res["fail"]
    return res


# ---------------------------------------------------------------- 回声对照组

async def run_echo_control(stt, llm, tts, vad, question_pcm: bytes, out: Path, *, echo_db: float | None,
                           guard=None, min_silence: float = 2.0, min_speech: float = 0.12,
                           entity_hold: bool = True, entity_silence_sec: float = 3.0,
                           split_kwargs: dict | None = None, two_pass=None) -> dict:
    """只放回声、用户不插话。出现 barge_in 就是一次自打断。"""
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(llm, "history"):
        llm.history.clear()
    mic = SimMic(silence(0.5) + question_pcm, total_sec=90, echo_db=echo_db)
    sink = FileSink(out / "reply.wav", tts.sample_rate, realtime=True, on_play=mic.heard)
    counts: dict[str, int] = defaultdict(int)

    def on_event(kind: str, trace) -> None:
        counts[kind] += 1
        if kind == "play_done":
            mic.stopped = True

    records = await run_session(mic, stt, llm, tts, sink, vad, split_kwargs=split_kwargs,
                                min_speech_sec=min_speech, min_silence_sec=min_silence, guard=guard,
                                entity_hold=entity_hold, entity_silence_sec=entity_silence_sec,
                                two_pass=two_pass, on_event=on_event)
    return {
        "echo_db": echo_db,
        "self_interrupted": any("barge_in" in r.events for r in records),
        "turns": len(records),
        "reply_sec": round(records[0].text.get("frames_played", 0) * 0.02, 2) if records else 0,
        "completed": bool(records) and "play_last" in records[0].events,
        "user_dbfs": round(level_in_speech(mic.user, active_range(mic.user)), 1),
        "echo_dbfs": round(level_in_speech(mic.room, active_range(mic.room)), 1),
        "guard": guard.__dict__ if guard is not None else BargeGuard().__dict__,
    }


# ---------------------------------------------------------------- ASR 评测集

def load_asr_set(set_dir: Path) -> list[dict]:
    """读数据集目录下的 manifest.json。

    格式是一个列表（或 {"items": [...]}），每条至少要有 file 和 text：
        [{"file": "test/0000.wav", "text": "参考文本", "seconds": 10.4}]
    file 相对数据集目录（也可以写绝对路径）；seconds 可有可无，缺了按音频长度算。
    """
    path = set_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{path} 应该是列表，或包含 items 列表的对象")
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or "file" not in item or "text" not in item:
            raise ValueError(f"{path} 第 {i} 条缺少 file 或 text：{item!r}")
        out.append({"file": item["file"], "text": item["text"], "seconds": item.get("seconds")})
    return out


async def eval_asr_set(stt, set_dir: Path, out: Path, *, stt2=None, lang: str = "zh",
                       limit: int = 0, stt_name: str = "") -> dict:
    """逐条跑识别，和参考文本比较：中文算 CER，英语算 WER。

    stt 是流式模型（SherpaSTT），stt2 是可选的离线模型（2-pass）。两边都按整段音频喂，
    不跑 VAD——和会话里 VAD 截出一句话的口径不同，这里的数字用来比较模型本身。
    结果（含每条的参考和识别文本）写到 out/result.json。
    """
    items = load_asr_set(set_dir)
    if limit > 0:
        items = items[:limit]
    if not items:
        raise ValueError(f"{set_dir}/manifest.json 里没有样本")
    metric = wer if lang == "en" else cer
    rows = []
    for i, item in enumerate(items):
        pcm = read_wav_16k_mono(set_dir / item["file"])
        seconds = item["seconds"] if item["seconds"] is not None else len(pcm) / 2 / SAMPLE_RATE
        stt.reset()
        t0 = now()
        for frame in iter_frames(pcm):
            await stt.feed(frame)
        hyp = await stt.finish()
        ms = (now() - t0) * 1000
        row = {"file": item["file"], "seconds": round(seconds, 2), "ref": item["text"],
               "hyp": hyp, "error": round(metric(item["text"], hyp), 4), "ms": round(ms, 1)}
        if stt2 is not None:
            t0 = now()
            hyp2 = await stt2.recognize(pcm)
            ms2 = (now() - t0) * 1000
            row.update({"hyp2": hyp2, "error2": round(metric(item["text"], hyp2), 4),
                        "ms2": round(ms2, 1)})
        rows.append(row)
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            print(f"  {i + 1}/{len(items)}", flush=True)

    def summary(error_key: str, ms_key: str) -> dict:
        errors = [r[error_key] for r in rows]
        times = [r[ms_key] for r in rows]
        return {
            "error_mean": float(np.mean(errors)), "error_median": float(np.median(errors)),
            "ms_mean": float(np.mean(times)), "ms_p95": float(np.percentile(times, 95)),
        }

    result = {
        "set": str(set_dir), "lang": lang, "metric": "wer" if lang == "en" else "cer",
        "n": len(rows),
        "models": {"stream": stt_name or None, "two_pass": getattr(stt2, "kind", None)},
        "stream": summary("error", "ms"),
        "two_pass": summary("error2", "ms2") if stt2 is not None else None,
        "rows": rows,
    }
    save_json(out / "result.json", result)
    return result
