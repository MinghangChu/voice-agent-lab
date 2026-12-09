"""连续会话：VAD 端点 + 打断状态机（W2）。

一条不停采集的音频流：

    采集 ──► [上行队列] ──► VAD ──► 端点检测 ──► STT ──┐
    (整个会话不停)                                     ├──► [事件队列] ──► 状态机 ──► 回复 worker ──► [下行队列] ──► 播放 worker ──► Sink
                                                      │   speech_start         (LLM → 切句 → TTS)                      ▲
                                         播放 worker ──┘   utterance_end                                            │
                                                           play_first / play_done                                   └── 打断：置标志位、取消任务、清队列 ──┘

四个状态（State）：
    LISTENING       只在听                    USER_SPEAKING   用户在说，partial 在更新
    THINKING        已判说完，还没出声        SPEAKING        助手在播

状态机只有一个循环：从事件队列取事件，按 TRANSITIONS 迁移。所有状态变化都在这一个地方发生。

打断：
    采集、VAD、端点检测不经过打断标志位，整个会话一直在听（「全局」的含义）。
    LLM、TTS、播放三处是在途的任务，它们看标志位 ctx.stop（一个 asyncio.Event，is_set() 就是标志位）。
    打断流程 _interrupt()：置位 → 取消回复和播放两个 worker 并等它们退出 → 清下行队列。
    顺序不能换：先停生产者再清队列，否则清完之后旧 worker 可能又放进来一帧。

标志位不复位，每次回复换一个新的：
    LLM 和 TTS 的 generate 跑在线程里，取消不了，只能靠停止开关自己退出。
    开关是一个函数，生成线程每一步（约 40ms）才调用它一次。如果置位之后马上复位
    （清队列只要几毫秒），线程大概率根本没看到，会接着把整句回复生成完，和新一轮抢 GPU。
    这个竞态在单元测试里用模拟线程复现了（test_interrupt_stops_the_generation_thread）。
    所以给每次回复配一个自己的 Event：被打断的那一次置位之后就永远是 True，下一次回复用新的。

2-pass（--asr-2pass）：
    流式识别负责「边说边出 partial」；判说完后，再把这句话的完整音频交给一个离线模型识别一遍，
    用第二遍的文本去回复。流式结果非空才跑第二遍（纯静音时离线模型会凭空认出「没」「我」），
    第二遍没有结果时保留流式结果。耗时记在 trace 的 stt2 里，asr_final 标记在它之后。
"""

import asyncio
import enum
from collections import deque
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

from .audio import FRAME_BYTES, FRAME_SEC, PLAY_FRAME_SEC, SAMPLE_RATE
from .endpoint import Endpointer
from .entity import looks_like_entity_tail
from .eot import WINDOW_BYTES, EOTModel, EOTPolicy
from .sentence import SentenceSplitter
from .sinks import AudioSink
from .sources import AudioSource
from .tracing import TurnTrace, now
from .vad import VAD, rms_db


TAIL_KEEP_SEC = 0.3        # 二次识别最多保留多长的句尾静音（见 _listen.finish_utterance）


@dataclass
class Item:
    """队列里的一个元素。data=None 表示「这轮结束了」。"""
    t: float             # 入队时刻 (perf_counter)
    data: bytes | None


class State(enum.Enum):
    LISTENING = "听"
    USER_SPEAKING = "用户在说"
    THINKING = "思考中"
    SPEAKING = "助手在说"

    def __str__(self) -> str:
        return self.value


# (当前状态, 事件) -> (新状态, 说明)。代码里的 if 分支必须和这张表一致
TRANSITIONS = {
    (State.LISTENING, "speech_start"): (State.USER_SPEAKING, "开口：STT 重置，喂开口前缓存"),
    (State.USER_SPEAKING, "utterance_end"): (State.THINKING, "判说完且识别到内容：启动回复"),
    (State.USER_SPEAKING, "utterance_end_empty"): (State.LISTENING, "判说完但没有识别到内容：不回复"),
    (State.THINKING, "play_first"): (State.SPEAKING, "出声了"),
    (State.THINKING, "speech_start"): (State.USER_SPEAKING, "还没出声用户又开口：取消回复，两段文本拼接（续说）"),
    (State.THINKING, "no_audio"): (State.LISTENING, "回复为空"),
    (State.SPEAKING, "speech_start"): (State.USER_SPEAKING, "播放中用户开口：打断"),
    (State.SPEAKING, "play_done"): (State.LISTENING, "播完"),
}


@dataclass
class BargeGuard:
    """防自打断的几道关口。只在 THINKING、SPEAKING 两个状态下生效，None 表示这一层不用。

    min_dbfs        能量门槛：播放期间帧能量低于它不算语音。这是起主要作用的一层
    min_speech_sec  防抖：播放期间连续有声要更久才算开口
    vad_threshold   阈值：播放期间把 VAD 的阈值抬高（只对有 threshold 属性的 VAD 生效）
    tail_sec        播放结束之后，这几道关口继续生效多久

    取值的依据（W2 回声对照，见 docs/W2-问题与解决方案.md）：
      回声 -30dB 时，能量门槛 -35dBFS 一层就够；阈值从 0.7 降到 0.5、防抖从 0.3s 降到 0.2s，
      自打断的临界点都还在 -18dB 附近。所以默认不再抬高阈值，防抖取 0.2s，
      这样插话的停播时间能快 100ms 左右。
    """
    min_speech_sec: float = 0.2
    vad_threshold: float | None = 0.5
    min_dbfs: float | None = -35.0
    tail_sec: float = 0.3       # 扬声器的最后一帧放完，回声还要经过延迟和一帧的边界才到麦克风，
                                # VAD 自己也有几十毫秒的拖尾。实测播完 115ms 后还会被尾音误触发


@dataclass
class Event:
    kind: str
    t: float = field(default_factory=now)
    data: dict = field(default_factory=dict)


class _Ctx:
    """整个会话共用的东西。只在事件循环线程里访问，不需要加锁。"""

    def __init__(self) -> None:
        self.up: asyncio.Queue = asyncio.Queue()
        self.down: asyncio.Queue = asyncio.Queue()
        self.events: asyncio.Queue = asyncio.Queue()
        self.stop = asyncio.Event()              # 全局打断标志位：set() 之后，这次回复的 LLM / TTS 就该停了
        self.guard_until = 0.0                    # 这个时刻之前，防自打断的三层继续生效
        self.state = State.LISTENING
        self.reply: asyncio.Task | None = None    # 当前这次回复的 worker
        self.player: asyncio.Task | None = None
        self.trace: TurnTrace | None = None       # 当前这一轮的时间线
        self.pending_text = ""                    # 思考期间被打断时，留给下一句拼接的文本
        self.sent_frames: list[list] = []         # 当前这次回复：[[句子, 已入队帧数], ...]
        self.played = 0                           # 当前这次回复已经播了几帧
        self.state_log: list[list] = []           # [距会话开始 ms, 原状态, 事件, 新状态]


# ---------------------------------------------------------------- worker

async def _feed(source: AudioSource, ctx: _Ctx) -> None:
    """采集 worker：音频帧 -> 上行队列。正常结束或出错都放一个 None。"""
    try:
        async for frame in source.frames():
            await ctx.up.put(Item(now(), frame))
    finally:
        await ctx.up.put(Item(now(), None))


def _frames(sec: float) -> int:
    return max(1, round(sec / FRAME_SEC))


def _utterance_start(preroll, at: int, level_db: float, max_quiet: int = 2) -> int:
    """这句话是从哪一帧开始的：从判开口的位置 at 往前找。

    只往前找「够响」的帧（不低于能量门槛 level_db），中间允许掉下去不超过 max_quiet 帧。

    - 不能把缓存整段喂给识别。播放期间缓存里是助手的回声，W2 实测回声只有 -48dBFS，
      识别照样把它解成了文字，新问题变成「知道端模打断一下帮我查一下明天的天气」。
    - 也不能只从 at 开始。用户某个音节说得轻一点，连续有声的计数会断开，at 落到这个词后面，
      开头就丢了（实测「等一等」的「等」字有一帧 -38dBFS，字错误率 40%）。
    """
    first_idx = preroll[0][0]
    start = at
    quiet = 0
    for i in range(at - 1, first_idx - 1, -1):
        if rms_db(preroll[i - first_idx][2]) >= level_db:
            start = i
            quiet = 0
        else:
            quiet += 1
            if quiet > max_quiet:
                break
    return start


async def _listen(ctx: _Ctx, vad: VAD, ep: Endpointer, stt, guard: BargeGuard,
                  preroll_sec: float, min_speech_sec: float, min_silence_sec: float,
                  entity_hold: bool, entity_silence_sec: float,
                  eot: EOTModel | None = None, eot_policy: EOTPolicy | None = None,
                  lang: str = "zh", two_pass=None) -> None:
    """VAD + 端点检测 + STT。整个会话一直在跑，不经过打断标志位。

    没开口时只跑 VAD，不喂 ASR（播放期间麦克风收到的回声不会进识别）。
    判开口时 STT 重置，先把「开口前缓存」里属于这句话的那几帧喂进去，再喂后面的。

    two_pass 不为 None 时，另外攒一份整句音频（utt_full，不像 utt 那样截断到 8 秒），
    跟着 utterance_end 一起交给状态机，由它调离线模型识别第二遍。

    eot 不为 None 时（语义端点模型，见 eot.py），静音达到 eot_policy.pause_sec 后每 recheck_sec 问一次模型：
    概率达到阈值立刻判说完；一直没达到，到 min_silence 照样判说完（兜底，和不开模型时一样）。
    """
    preroll: deque[tuple[int, float, bytes]] = deque(maxlen=_frames(preroll_sec))
    base_threshold = getattr(vad, "threshold", None)
    level = guard.min_dbfs if guard.min_dbfs is not None else -45.0   # 多响才算「用户在说话」
    idx = 0
    in_speech = False
    trace: TurnTrace | None = None
    last_partial = ""
    last_speech_t = 0.0
    entity_active = False       # 当前这段静音是否因为句尾像实体而放宽过
    entity_marked = False       # 这一轮是否已经记过 entity_hold
    policy = eot_policy or EOTPolicy()
    utt = bytearray()           # 当前这句话的音频（开口以来，含句中静音），语义端点模型的输入
    utt_full = bytearray()      # 2-pass 的输入：整句音频，不截断（最多一句话的 max_utterance 秒）
    utt_trail = 0               # utt_full 末尾已经积累了多少帧静音（判说完后去掉，见 finish_utterance）
    check_at = policy.pause_sec  # 静音累计到这么久时问下一次模型（按静音时长计，不按墙钟时间）

    async def finish_utterance() -> None:
        """判说完：收尾 STT，通知状态机。"""
        nonlocal in_speech
        in_speech = False
        trace.events["speech_stop"] = last_speech_t     # 最后一帧语音被采到的时刻
        trace.counts["speech_stop"] = 1
        trace.mark("endpoint")
        vad.reset()
        final = await stt.finish()
        data = {"text": final}
        if two_pass is not None:
            # 句尾静音最多留 0.3 秒。真人数据（FLEURS 200 条）上保留 0.3 秒比只留 64ms 字错误率更低
            # （7.48% 对 8.95%），而 min_silence 可能是 2 秒，全喂进去又慢又可能让离线模型补字。
            trail_bytes = utt_trail * FRAME_BYTES
            trim = max(0, trail_bytes - int(TAIL_KEEP_SEC * SAMPLE_RATE) * 2)
            data["pcm"] = bytes(utt_full[:len(utt_full) - trim])
            utt_full.clear()
        ctx.events.put_nowait(Event("utterance_end", data=data))

    while True:
        item = await ctx.up.get()
        if item.data is None:
            break
        # 助手在出声、或者刚出完声的尾音里：按更严的标准判断是不是用户插话
        guarded = ctx.state in (State.THINKING, State.SPEAKING) or now() < ctx.guard_until
        if base_threshold is not None:
            vad.threshold = guard.vad_threshold if guarded and guard.vad_threshold is not None else base_threshold
        ep.min_speech_sec = guard.min_speech_sec if guarded else min_speech_sec

        is_speech = vad.feed(item.data)
        if is_speech and guarded and guard.min_dbfs is not None and rms_db(item.data) < guard.min_dbfs:
            is_speech = False
        preroll.append((idx, item.t, item.data))
        idx += 1

        # 句尾像数字、邮箱、地址这类没说完的实体时，把这段静音的阈值放宽到更长的上限。
        # 只在静音期间生效；重新出现语音就恢复。partial 比语音晚一两个解码块到，2 秒阈值有足够余量。
        if is_speech:
            entity_active = entity_marked = False
            check_at = policy.pause_sec
        elif entity_hold and looks_like_entity_tail(last_partial):
            entity_active = True
            if trace is not None and not entity_marked:
                trace.mark("entity_hold")
                trace.text["entity_hold_partial"] = last_partial[-40:]
                entity_marked = True
        ep.min_silence_sec = entity_silence_sec if entity_active else min_silence_sec

        fed_now = False
        for name, at in ep.feed(is_speech):
            if name == "speech_start":
                trace = TurnTrace(0)
                trace.text["interrupted"] = False
                onset = next(t for i, t, _ in preroll if i == at)
                trace.events["turn_start"] = onset              # 一轮从用户真正开口算起
                trace.events["speech_start"] = onset
                trace.counts["speech_start"] = 1
                stt.reset()
                in_speech, last_partial = True, ""
                # 从 at 往前找这句话真正的开头（见 _utterance_start），从那里开始喂
                first = _utterance_start(preroll, at, level)
                utt.clear()
                utt_full.clear()
                utt_trail = 0
                for i, t, f in preroll:
                    if i >= first:
                        await stt.feed(f)
                        trace.wait("up", t)
                        utt.extend(f)
                        if two_pass is not None:
                            utt_full.extend(f)
                    if i == idx - 1:
                        fed_now = True
                ctx.events.put_nowait(Event("speech_start", t=onset, data={"trace": trace}))
            else:
                await finish_utterance()

        # 语义端点模型：静音达到 pause_sec 后问「说完了吗」，没达到阈值就隔 recheck_sec 再问。
        # 模型在线程里跑，等它的这几毫秒里新来的帧留在队列里，不会丢；这期间 ep 的状态也不会变。
        if eot is not None and ep.in_speech and not is_speech and ep.silence_sec >= check_at:
            t0 = now()
            prob = await asyncio.to_thread(eot.prob_end_of_turn, bytes(utt), lang)
            check_at = ep.silence_sec + policy.recheck_sec
            trace.mark("eot_check")               # 每问一次记一个
            trace.text.setdefault("eot_checks", []).append(
                {"silence_sec": round(ep.silence_sec, 2), "prob": round(prob, 3),
                 "ms": round((now() - t0) * 1000, 1)})
            if prob >= policy.threshold:
                ep.close()
                await finish_utterance()

        if in_speech and not fed_now:
            utt.extend(item.data)                # 含句中的静音帧：停顿本身也是模型的依据
            if len(utt) > WINDOW_BYTES:
                del utt[:len(utt) - WINDOW_BYTES]
            if two_pass is not None:
                utt_full.extend(item.data)
                utt_trail = 0 if is_speech else utt_trail + 1
            text = await stt.feed(item.data)
            trace.wait("up", item.t)
            if is_speech:
                last_speech_t = item.t
            if text and text != last_partial:
                if "asr_partial_first" not in trace.events:
                    trace.mark("asr_partial_first")
                    trace.text["partial_first"] = text
                trace.counts["partial"] = trace.counts.get("partial", 0) + 1
                last_partial = text
                trace.text["partial_last"] = text

    # 采集结束了。用户还在说的话，按判说完处理
    if in_speech:
        await finish_utterance()
    ctx.events.put_nowait(Event("capture_eof"))


async def _sentences(tokens: AsyncIterator[str], splitter: SentenceSplitter,
                     trace: TurnTrace) -> AsyncIterator[str]:
    """把 LLM 的 token 流切成句子。"""
    async for token in tokens:
        trace.mark("llm_first_token")
        trace.text["reply_raw"] = trace.text.get("reply_raw", "") + token
        for sent in splitter.push(token):
            trace.mark("sentence_first")
            trace.text.setdefault("sentences", []).append(sent)
            yield sent
    for sent in splitter.flush():
        trace.mark("sentence_first")
        trace.text.setdefault("sentences", []).append(sent)
        yield sent
    trace.mark("llm_last_token")
    trace.mark("sentence_last")


async def _reply(ctx: _Ctx, prompt: str, llm, tts, split_kwargs: dict | None) -> None:
    """回复 worker：LLM -> 切句 -> TTS -> 下行队列。每次回复起一个，可以被取消。

    should_stop 是给线程里的 generate 用的停止开关：线程本身取消不了，靠它让 generate 自己退出。
    这个函数被取消时，正在合成的那一句剩下的音频自然就丢了，不会进下行队列。
    """
    trace = ctx.trace
    trace.text["prompt"] = prompt
    stop = ctx.stop                           # 这次回复自己的标志位。线程里也会调用，只读它
    should_stop = stop.is_set
    async for sent in _sentences(llm.stream(prompt, should_stop=should_stop, remember=False),
                                 SentenceSplitter(**(split_kwargs or {})), trace):
        if should_stop():
            return
        t0 = now()                   # 这一句开始合成
        first_frame = True
        row = [sent, 0]
        ctx.sent_frames.append(row)
        async for frame in tts.synthesize(sent, should_stop=should_stop):
            if should_stop():
                return               # 合成期间被打断：这一句剩下的音频丢掉
            if first_frame:
                trace.mark("tts_first_audio")
                # 每句的纯合成耗时（不含 LLM），单位 ms
                trace.text.setdefault("tts_synth_ms", []).append(round((now() - t0) * 1000, 1))
                first_frame = False
            await ctx.down.put(Item(now(), frame))
            row[1] += 1
    trace.mark("tts_last_audio")
    await ctx.down.put(Item(now(), None))
    ctx.events.put_nowait(Event("reply_done"))


async def _play(ctx: _Ctx, sink: AudioSink) -> None:
    """播放 worker：下行队列 -> Sink。每次回复起一个，可以被取消。"""
    trace = ctx.trace
    wrote = 0
    try:
        while True:
            item = await ctx.down.get()
            trace.wait("down", item.t)
            if item.data is None:
                break
            trace.mark("play_first")
            if wrote == 0:
                ctx.events.put_nowait(Event("play_first"))   # 第一帧开始播：THINKING -> SPEAKING
            ctx.played += 1
            wrote += 1
            await sink.write(item.data)
        trace.mark("play_last")
        ctx.events.put_nowait(Event("play_done"))
    except asyncio.CancelledError:
        if wrote:
            trace.mark("play_stop")     # 播了一部分被打断
        raise


# ---------------------------------------------------------------- 打断

def _split_spoken(ctx: _Ctx) -> tuple[str, str]:
    """按「已经播了几帧」把这次回复分成两部分：播出去的句子、没播的句子。

    音频已经开始播的句子算播出去（哪怕只播了一半）；后面的句子都算没播。
    """
    played = ctx.played
    spoken, dropped = [], []
    for sent, n in ctx.sent_frames:
        if played > 0 and n > 0:
            spoken.append(sent)
            played -= n
        else:
            dropped.append(sent)
    return "".join(spoken), "".join(dropped)


async def _interrupt(ctx: _Ctx, llm, tts) -> None:
    """打断：停 TTS、清在途队列。调用前 state 一定是 THINKING 或 SPEAKING。"""
    trace = ctx.trace
    trace.mark("barge_in")
    t0 = now()
    ctx.stop.set()                                            # 1. 置位：LLM / TTS 的停止开关看到它就停
    tasks = [t for t in (ctx.reply, ctx.player) if t is not None]
    for t in tasks:
        t.cancel()                                            # 2. 先停生产者，并等它们真的退出
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for t, r in zip(tasks, results):                          # 取消是预期的；别的异常不能当成取消吞掉
        if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError) and not t.cancelled():
            raise r

    n = 0
    while not ctx.down.empty():                               # 3. 再清在途队列
        if ctx.down.get_nowait().data is not None:            # 结束标记（None）不计入帧数
            n += 1

    # LLM、TTS 是不是还在跑，问线程自己（generating / synthesizing），不看消费端读到哪了。
    # 消费端可能正卡在 TTS 合成里，还没读到 LLM 的最后一个 token，但生成线程其实早就返回了。
    # W2 实测时就是这样误判过一次，把新一轮的生成结束时刻当成了旧的，得出「LLM 2.6 秒才停」的错误结论
    llm_pending = getattr(llm, "generating", None)
    if llm_pending is None:
        llm_pending = "llm_last_token" not in trace.events      # 假实现没有这个标记，退回看消费端
    tts_pending = getattr(tts, "synthesizing", None)
    if tts_pending is None:
        tts_pending = "tts_last_audio" not in trace.events and bool(ctx.sent_frames)
    if llm_pending:
        trace.mark("llm_stop")
    if tts_pending:
        trace.mark("tts_stop")
    trace.mark("queue_cleared")
    trace.counts["queue_cleared"] = n
    spoken, dropped = _split_spoken(ctx)
    trace.text["interrupt"] = {
        "stop_ms": round((now() - t0) * 1000, 1),             # 置位到两个 worker 都退出
        "played_sec": round(ctx.played * PLAY_FRAME_SEC, 2),   # 打断之前实际播了多久
        "dropped_frames": n,
        "dropped_sec": round(n * PLAY_FRAME_SEC, 2),
        "llm_pending": llm_pending,
        "tts_pending": tts_pending,
        "reply_spoken": spoken,
        "reply_dropped": dropped,
    }
    if spoken:
        llm.record(trace.text["asr_text"], spoken)            # 历史里只写实际播出去的部分
    ctx.reply = ctx.player = None


# ---------------------------------------------------------------- 会话

async def run_session(source: AudioSource, stt, llm, tts, sink: AudioSink, vad: VAD, *,
                      split_kwargs: dict | None = None, min_speech_sec: float = 0.12,
                      min_silence_sec: float = 2.0, max_utterance_sec: float = 30.0,
                      guard: BargeGuard | None = None, preroll_sec: float = 1.0,
                      entity_hold: bool = True, entity_silence_sec: float = 3.0,
                      eot: EOTModel | None = None, eot_policy: EOTPolicy | None = None,
                      two_pass=None, lang: str = "zh",
                      on_event: Callable[[str, TurnTrace | None], None] | None = None) -> list[TurnTrace]:
    """跑完一段连续的音频：里面有几句话就回复几次，播放中用户开口就打断。

    eot 是可选的语义端点模型（见 eot.py）：给了的话，静音 eot_policy.pause_sec 后由模型判断是否说完，
    min_silence_sec 退为兜底的上限。

    two_pass 是可选的离线识别模型（见 stt.SherpaOfflineSTT）：判说完后把整句音频再识别一遍，
    用它返回的文本去回复。只替换文本，不参与端点判断；流式结果为空时不跑（避免静音被认出字）。

    返回每一轮的时间线。被打断的那一轮单独算一条记录，interrupted 为 True；
    插话之后的新回复是下一条记录。任何 worker 出错都会抛出来，不会假装成功。
    """
    guard = guard or BargeGuard()
    ctx = _Ctx()
    ep = Endpointer(min_speech_sec, min_silence_sec, max_utterance_sec)
    records: list[TurnTrace] = []
    t_session = now()
    next_id = 1
    source_done = False

    def step(kind: str, new_state: State | None) -> None:
        old = ctx.state
        if new_state is not None:
            ctx.state = new_state
        row = [round((now() - t_session) * 1000, 1), str(old), kind,
               str(new_state) if new_state is not None else ""]
        ctx.state_log.append(row)
        if new_state is not None and ctx.trace is not None:
            ctx.trace.text.setdefault("state_log", []).append(row)   # 这一轮自己的状态迁移，跟着这条日志走
        if on_event:
            on_event(kind, ctx.trace)

    def close_turn(**flags) -> None:
        nonlocal next_id
        tr = ctx.trace
        tr.turn_id = next_id
        next_id += 1
        tr.text["frames_played"] = ctx.played                       # 这次回复实际播出的帧数
        tr.text["frames_produced"] = sum(n for _, n in ctx.sent_frames)   # 合成出来、放进下行队列的帧数
        ctx.sent_frames, ctx.played = [], 0
        tr.text.update(flags)
        tr.mark("turn_end")
        records.append(tr)
        ctx.trace = None
        ctx.pending_text = ""

    def watch(task: asyncio.Task) -> None:
        """worker 自己出错：通知状态机，不能吞掉。"""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            ctx.events.put_nowait(Event("failed", data={"exc": exc}))

    def spawn(coro) -> asyncio.Task:
        """起一个 worker，并盯着它：自己出错要通知状态机，不能吞掉。"""
        task = asyncio.create_task(coro)
        task.add_done_callback(watch)
        return task

    feeder = spawn(_feed(source, ctx))
    listener = spawn(_listen(ctx, vad, ep, stt, guard, preroll_sec, min_speech_sec,
                             min_silence_sec, entity_hold, entity_silence_sec,
                             eot=eot, eot_policy=eot_policy, lang=lang, two_pass=two_pass))

    try:
        while True:
            ev = await ctx.events.get()
            kind = ev.kind
            if kind == "speech_start":
                if ctx.state in (State.THINKING, State.SPEAKING):
                    # 思考期间（还没出声）又开口算「续说」：已经识别到的文本留给下一句拼接
                    pending = ctx.trace.text.get("asr_text", "") if not ctx.played else ""
                    ctx.trace.text.setdefault("state_log", []).append(
                        [round((now() - t_session) * 1000, 1), str(ctx.state), "barge_in", str(State.USER_SPEAKING)])
                    if on_event:
                        on_event("barge_in", ctx.trace)
                    await _interrupt(ctx, llm, tts)
                    close_turn(interrupted=True)
                    ctx.pending_text = pending
                elif ctx.state == State.USER_SPEAKING:
                    # 端点检测器保证不会走到这里（判完上一段才会再判开口）。真发生了就按续说处理
                    pending = ctx.trace.text.get("partial_last", "")
                    close_turn(aborted=True, note="上一段还没判完就又开口，按续说处理")
                    ctx.pending_text = pending
                ctx.trace = ev.data["trace"]
                step("speech_start", State.USER_SPEAKING)

            elif kind == "utterance_end":
                text = ev.data["text"]
                trace = ctx.trace
                pcm = ev.data.get("pcm") or b""
                if two_pass is not None and text.strip() and pcm:
                    # 第二遍：离线模型看完整句话。放在状态机里跑而不是 _listen 里，
                    # 这样等它的这 100ms 里 VAD 照样在判开口，新的 speech_start 只是排队等着
                    t0 = now()
                    alt = await two_pass.recognize(pcm)
                    trace.busy("stt2", now() - t0)
                    trace.mark("asr_2pass")
                    trace.text["asr_2pass_ms"] = round((now() - t0) * 1000, 1)
                    trace.text["asr_1pass"] = text
                    if alt.strip():
                        text = alt
                    else:
                        trace.text["asr_2pass_note"] = "第二遍没有结果，保留流式结果"
                trace.text["asr_text"] = text
                trace.text["n_user_chars"] = len(text)
                prompt = ctx.pending_text + text
                if ctx.pending_text:
                    trace.text["merged_prefix"] = ctx.pending_text
                trace.mark("asr_final")
                if not prompt.strip():
                    trace.text["note"] = "没识别到内容，本轮不回复"
                    step("utterance_end_empty", State.LISTENING)
                    close_turn()
                else:
                    ctx.sent_frames = []
                    ctx.played = 0
                    ctx.stop = asyncio.Event()                 # 新的回复配一个新的标志位
                    ctx.reply = spawn(_reply(ctx, prompt, llm, tts, split_kwargs))
                    ctx.player = spawn(_play(ctx, sink))
                    step("utterance_end", State.THINKING)

            elif kind == "play_first":
                if ctx.state == State.THINKING:
                    step("play_first", State.SPEAKING)
                else:
                    step("play_first", None)

            elif kind == "play_done":
                if ctx.state == State.SPEAKING:
                    # 播完了：LLM 早已说完，历史里写完整的一问一答
                    llm.record(ctx.trace.text["prompt"], ctx.trace.text.get("reply_raw", ""))
                    ctx.guard_until = now() + guard.tail_sec     # 回声的尾音还没散，把关再留一会儿
                    step("play_done", State.LISTENING)
                else:
                    trace = ctx.trace
                    trace.text["note"] = "回复没有可播的音频"
                    step("no_audio", State.LISTENING)
                close_turn()
                ctx.reply = ctx.player = None

            elif kind == "capture_eof":
                source_done = True
                step("capture_eof", None)

            elif kind == "failed":
                raise ev.data["exc"]

            else:
                step(kind, None)

            if source_done and ctx.state == State.LISTENING:
                # 正常走到头了。采集和 VAD 这两个 worker 如果在最后关头出了错，也要抛出来
                await asyncio.gather(feeder, listener, return_exceptions=True)
                for task in (feeder, listener):
                    if not task.cancelled() and task.exception() is not None:
                        raise task.exception()
                break
    finally:
        # 正常结束或出错：把所有还在跑的 worker 收掉，再关 Sink
        rest = [t for t in (ctx.reply, ctx.player, listener, feeder) if t is not None]
        for t in rest:
            t.cancel()
        await asyncio.gather(*rest, return_exceptions=True)
        await sink.close()

    return records
