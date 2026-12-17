"""连续会话：VAD 端点 + 打断状态机。

一条不停采集的音频流：

    采集 ──► [上行队列] ──► VAD ──► 端点检测 ──► 回合引擎 ──┐ speech_start / utterance_end / play_first / play_done
    (整个会话不停)                                           ▼
                     [事件队列] ──► 状态机 ──► 回复 worker ──► [下行队列] ──► 播放 worker ──► Sink
                                    ▲            (引擎产出音频帧)
                                    └── 打断：置标志位、取消回复和播放、清下行队列、停引擎生成

四个状态（State）：
    LISTENING       只在听                    USER_SPEAKING   用户在说，partial 在更新
    THINKING        已判说完，还没出声        SPEAKING        助手在播

状态机只有一个循环：从事件队列取事件，按下面的分支迁移。所有状态变化都在这一个地方发生。

路线差异在回合引擎（dialog/engine.py）：级联引擎做流式识别 + LLM + TTS；
单工端到端引擎把整句音频交给端到端模型。外部端点（VAD / 语义端点）、状态机和打断对两条路线一致。

打断：
    采集、VAD、端点检测不经过打断标志位，整个会话一直在听（「全局」的含义）。
    引擎生成、播放是在途任务，它们看标志位 ctx.stop（一个 asyncio.Event，is_set() 就是标志位）。
    打断流程 _interrupt()：置位 → 取消回复和播放两个 worker 并等它们退出 → 清下行队列 → 通知引擎停生成。
    顺序不能换：先停生产者再清队列，否则清完之后旧 worker 可能又放进来一帧。

标志位不复位，每次回复换一个新的：
    生成跑在线程或远程服务里，取消不了，只能靠停止开关自己退出。
    如果置位之后马上复位（清队列只要几毫秒），生成方大概率根本没看到，会接着把整句回复生成完，和新一轮抢 GPU。
    这个竞态在单元测试里用模拟线程复现了（test_interrupt_stops_the_generation_thread）。
    所以给每次回复配一个自己的 Event：被打断的那一次置位之后就永远是 True，下一次回复用新的。

二次识别（--asr-2pass）在级联引擎的 prepare_utterance 里，不在监听 worker 里跑。
"""

import asyncio
import enum
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Callable

from ..audio.format import FRAME_BYTES, PLAY_FRAME_SEC, SAMPLE_RATE, frames_for, rms_db
from ..audio.sinks import AudioSink
from ..audio.sources import AudioSource
from ..core.config import SessionConfig
from ..core.tracing import TraceEvent, TurnTrace, now
from ..endpointing.detector import Endpointer
from ..endpointing.entity import looks_like_entity_tail
from ..endpointing.eot import WINDOW_BYTES, EOTModel
from ..endpointing.vad import VAD
from ..services.factory import Services
from ..services.llm import ToolRecord
from ..services.tts import Backchannel
from .conversation import Conversation
from .engine import EngineSession, Utterance
from .prompt import PromptSource

TAIL_KEEP_SEC = 0.3        # 整句音频最多保留多长的句尾静音（二次识别和端到端模型共用）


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


class EventKind(str, enum.Enum):
    """状态机的事件名。值就是状态日志里记的字符串。"""

    SPEECH_START = "speech_start"
    UTTERANCE_END = "utterance_end"
    UTTERANCE_END_EMPTY = "utterance_end_empty"
    PLAY_FIRST = "play_first"
    PLAY_DONE = "play_done"
    NO_AUDIO = "no_audio"
    PROACTIVE_OPEN = "proactive_open"
    CAPTURE_EOF = "capture_eof"
    FAILED = "failed"
    REPLY_DONE = "reply_done"
    BARGE_IN = "barge_in"

    def __str__(self) -> str:
        return self.value


@dataclass
class Event:
    kind: EventKind
    t: float = field(default_factory=now)
    data: dict = field(default_factory=dict)


class _Ctx:
    """整个会话共用的东西。只在事件循环线程里访问，不需要加锁。"""

    def __init__(self) -> None:
        self.started = now()                     # 会话起点，所有 session_start_ms 都以它为零点
        self.turn_ids = count(1)                 # 轮次编号在开口时就分配，浏览器要靠它关联
        self.up: asyncio.Queue = asyncio.Queue()
        self.down: asyncio.Queue = asyncio.Queue()
        self.events: asyncio.Queue = asyncio.Queue()
        self.stop = asyncio.Event()              # 全局打断标志位：set() 之后，这次回复的生成该停了
        self.guard_until = 0.0                    # 这个时刻之前，防自打断的三层继续生效
        self.state = State.LISTENING
        self.reply: asyncio.Task | None = None    # 当前这次回复的 worker
        self.player: asyncio.Task | None = None
        self.trace: TurnTrace | None = None       # 当前这一轮的时间线
        self.pending_text = ""                    # 思考期间被打断时，留给下一句拼接的文本
        self.sent_frames: list[list] = []         # 当前这次回复：[[句子, 已入队帧数], ...]
        self.played = 0                           # 当前这次回复已经播了几帧
        self.state_log: list[list] = []           # [距会话开始 ms, 原状态, 事件, 新状态]
        self.tool_log: list[ToolRecord] = []      # 这次回复里执行过的工具调用
        self.filler_frames = 0                    # 这次回复里入队的话术帧数（都在回复音频之前）
        self.sink_lock = asyncio.Lock()           # 回复和附和不能同时往 Sink 写
        self.backchannel: asyncio.Task | None = None
        self.backchannel_index = 0
        self.heard_speech = False                 # 用户是否已经开过口（决定要不要主动开场）


# ---------------------------------------------------------------- worker

async def _feed(source: AudioSource, ctx: _Ctx) -> None:
    """采集 worker：音频帧 -> 上行队列。正常结束或出错都放一个 None。"""
    try:
        async for frame in source.frames():
            await ctx.up.put(Item(now(), frame))
    finally:
        await ctx.up.put(Item(now(), None))


def utterance_start(preroll, at: int, level_db: float, max_quiet: int = 2) -> int:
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


async def _listen(ctx: _Ctx, vad: VAD, ep: Endpointer, engine: EngineSession, config: SessionConfig,
                  eot: EOTModel | None) -> None:
    """VAD + 端点检测 + 引擎输入。整个会话一直在跑，不经过打断标志位。

    没开口时只跑 VAD。判开口时让引擎开始一轮输入，先把「开口前缓存」里属于这句话的那几帧喂进去，
    再喂后面的。整句音频（utt_full）跟着 utterance_end 一起交给状态机，
    由引擎决定怎么用（级联做二次识别，端到端做 prefill）。

    eot 不为 None 时（语义端点模型，见 eot.py），静音达到 eot_policy.pause_sec 后每 recheck_sec 问一次模型：
    概率达到阈值立刻判说完；一直没达到，到 min_silence 照样判说完（兜底，和不开模型时一样）。
    """
    guard, policy = config.guard, config.eot_policy
    preroll: deque[tuple[int, float, bytes]] = deque(maxlen=frames_for(config.preroll_sec))
    base_threshold = vad.threshold
    level = guard.min_dbfs if guard.min_dbfs is not None else -45.0   # 多响才算「用户在说话」
    idx = 0
    in_speech = False
    trace: TurnTrace | None = None
    last_partial = ""
    last_speech_t = 0.0
    entity_active = False       # 当前这段静音是否因为句尾像实体而放宽过
    entity_marked = False       # 这一轮是否已经记过 entity_hold
    utt = bytearray()           # 当前这句话的音频（开口以来，含句中静音），语义端点模型的输入
    utt_full = bytearray()      # 整句音频，不截断（最多一句话的 max_utterance 秒）
    utt_trail = 0               # utt_full 末尾已经积累了多少帧静音（判说完后去掉）
    check_at = policy.pause_sec  # 静音累计到这么久时问下一次模型（按静音时长计，不按墙钟时间）

    async def finish_utterance() -> None:
        """判说完：收尾引擎输入，通知状态机。"""
        nonlocal in_speech, utt_trail
        assert trace is not None
        in_speech = False
        trace.events[TraceEvent.SPEECH_STOP] = last_speech_t     # 最后一帧语音被采到的时刻
        trace.counts[TraceEvent.SPEECH_STOP] = 1
        trace.mark(TraceEvent.ENDPOINT)
        vad.reset()
        # 句尾静音最多留 0.3 秒。真人数据（FLEURS 200 条）上保留 0.3 秒比只留 64ms 字错误率更低
        # （7.48% 对 8.95%），而 min_silence 可能是 2 秒，全喂进去又慢又可能让离线模型补字。
        trail_bytes = utt_trail * FRAME_BYTES
        trim = max(0, trail_bytes - int(TAIL_KEEP_SEC * SAMPLE_RATE) * 2)
        pcm = bytes(utt_full[:len(utt_full) - trim]) if trim else bytes(utt_full)
        utt_full.clear()
        utt_trail = 0
        utterance = await engine.end_utterance(pcm)
        ctx.events.put_nowait(Event(EventKind.UTTERANCE_END, data={"utterance": utterance}))

    while True:
        item = await ctx.up.get()
        if item.data is None:
            break
        # 助手在出声、或者刚出完声的尾音里：按更严的标准判断是不是用户插话
        guarded = ctx.state in (State.THINKING, State.SPEAKING) or now() < ctx.guard_until
        if base_threshold is not None:
            vad.threshold = guard.vad_threshold if guarded and guard.vad_threshold is not None else base_threshold
        ep.min_speech_sec = guard.min_speech_sec if guarded else config.min_speech_sec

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
        elif config.entity_hold and looks_like_entity_tail(last_partial):
            entity_active = True
            if trace is not None and not entity_marked:
                trace.mark(TraceEvent.ENTITY_HOLD)
                trace.text["entity_hold_partial"] = last_partial[-40:]
                entity_marked = True
        ep.min_silence_sec = config.entity_silence_sec if entity_active else config.min_silence_sec

        fed_now = False
        for name, at in ep.feed(is_speech):
            if name == "speech_start":
                onset = next(t for i, t, _ in preroll if i == at)
                last_speech_t = item.t                   # 触发开口的当前帧就是语音；这一帧会被 fed_now 跳过
                trace = TurnTrace(next(ctx.turn_ids), session_start_sec=onset - ctx.started)
                trace.text["interrupted"] = False
                trace.events[TraceEvent.TURN_START] = onset              # 一轮从用户真正开口算起
                trace.events[TraceEvent.SPEECH_START] = onset
                trace.counts[TraceEvent.SPEECH_START] = 1
                engine.begin_utterance()
                in_speech, last_partial = True, ""
                # 从 at 往前找这句话真正的开头（见 utterance_start），从那里开始喂
                first = utterance_start(preroll, at, level)
                utt.clear()
                utt_full.clear()
                utt_trail = 0
                for i, t, f in preroll:
                    if i >= first:
                        await engine.feed_utterance(f)
                        trace.wait("up", t)
                        utt.extend(f)
                        utt_full.extend(f)
                    if i == idx - 1:
                        fed_now = True
                ctx.events.put_nowait(Event(EventKind.SPEECH_START, t=onset, data={"trace": trace}))
            else:
                await finish_utterance()

        # 语义端点模型：静音达到 pause_sec 后问「说完了吗」，没达到阈值就隔 recheck_sec 再问。
        # 模型在线程里跑，等它的这几毫秒里新来的帧留在队列里，不会丢；这期间 ep 的状态也不会变。
        if eot is not None and ep.in_speech and not is_speech and ep.silence_sec >= check_at:
            assert trace is not None
            t0 = now()
            prob = await asyncio.to_thread(eot.prob_end_of_turn, bytes(utt), config.lang)
            check_at = ep.silence_sec + policy.recheck_sec
            trace.mark(TraceEvent.EOT_CHECK)               # 每问一次记一个
            trace.text.setdefault("eot_checks", []).append(
                {"silence_sec": round(ep.silence_sec, 2), "prob": round(prob, 3),
                 "ms": round((now() - t0) * 1000, 1)})
            if prob >= policy.threshold:
                ep.close()
                await finish_utterance()

        if in_speech and not fed_now:
            assert trace is not None
            utt.extend(item.data)                # 含句中的静音帧：停顿本身也是模型的依据
            if len(utt) > WINDOW_BYTES:
                del utt[:len(utt) - WINDOW_BYTES]
            utt_full.extend(item.data)
            utt_trail = 0 if is_speech else utt_trail + 1
            text = await engine.feed_utterance(item.data)
            trace.wait("up", item.t)
            if is_speech:
                last_speech_t = item.t
            if text and text != last_partial:
                if "asr_partial_first" not in trace.events:
                    trace.mark(TraceEvent.ASR_PARTIAL_FIRST)
                    trace.text["partial_first"] = text
                trace.counts["partial"] = trace.counts.get("partial", 0) + 1
                last_partial = text
                trace.text["partial_last"] = text

    # 采集结束了。用户还在说的话，按判说完处理
    if in_speech:
        await finish_utterance()
    ctx.events.put_nowait(Event(EventKind.CAPTURE_EOF))


async def _stop_backchannel(ctx: _Ctx) -> None:
    task = ctx.backchannel
    if task is None:
        return
    ctx.backchannel = None
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


async def _backchannel_loop(ctx: _Ctx, sink: AudioSink, clips: Backchannel, config: SessionConfig) -> None:
    delay = config.proactive.backchannel_after_sec
    while True:
        await asyncio.sleep(delay)
        if ctx.state != State.USER_SPEAKING:
            return
        frames = await clips.frames(ctx.backchannel_index)
        ctx.backchannel_index += 1
        for frame in frames:
            if ctx.state != State.USER_SPEAKING:
                return
            async with ctx.sink_lock:
                if ctx.state != State.USER_SPEAKING:
                    return
                await sink.write(frame)
        if frames and ctx.trace is not None:
            ctx.trace.text["backchannel"] = ctx.trace.text.get("backchannel", 0) + 1
        delay = config.proactive.backchannel_interval_sec


async def _maybe_open(ctx: _Ctx, delay: float) -> None:
    await asyncio.sleep(delay)
    if ctx.state == State.LISTENING and not ctx.heard_speech:
        ctx.events.put_nowait(Event(EventKind.PROACTIVE_OPEN))


async def _reply(ctx: _Ctx, stream, conversation: Conversation) -> None:
    """回复 worker：把引擎产出的音频帧写进下行队列。每次回复起一个，可以被取消。

    stream(should_stop) 返回引擎的音频帧异步迭代器（级联或端到端）。
    引擎自己负责写 trace 里的文字、工具和模型阶段事件；这里只做下行队列和帧记账。
    """
    trace = ctx.trace
    assert trace is not None
    stop = ctx.stop
    should_stop = stop.is_set
    current_part: int | None = None
    row: list[Any] | None = None
    async for chunk in stream(should_stop):
        if should_stop():
            return
        if row is None or chunk.part_id != current_part:
            row = [chunk.part, 0]
            ctx.sent_frames.append(row)
            current_part = chunk.part_id
        if chunk.filler:
            ctx.filler_frames += 1
        await ctx.down.put(Item(now(), chunk.pcm))
        row[1] += 1
    await ctx.down.put(Item(now(), None))
    ctx.events.put_nowait(Event(EventKind.REPLY_DONE))


async def _play(ctx: _Ctx, sink: AudioSink) -> None:
    """播放 worker：下行队列 -> Sink。每次回复起一个，可以被取消。"""
    trace = ctx.trace
    assert trace is not None
    wrote = 0
    try:
        while True:
            item = await ctx.down.get()
            trace.wait("down", item.t)
            if item.data is None:
                break
            trace.mark(TraceEvent.PLAY_FIRST)
            if wrote == 0:
                ctx.events.put_nowait(Event(EventKind.PLAY_FIRST))   # 第一帧开始播：THINKING -> SPEAKING
            if ctx.played >= ctx.filler_frames and TraceEvent.ANSWER_FIRST not in trace.events:
                trace.mark(TraceEvent.ANSWER_FIRST)                  # 话术之后，答案的第一个字开始播
                async with ctx.sink_lock:
                    await sink.begin(trace.turn_id)                  # 浏览器据此关联这一轮的音频
            ctx.played += 1
            wrote += 1
            async with ctx.sink_lock:
                await sink.write(item.data)
        trace.mark(TraceEvent.PLAY_LAST)
        ctx.events.put_nowait(Event(EventKind.PLAY_DONE))
    except asyncio.CancelledError:
        if wrote:
            trace.mark(TraceEvent.PLAY_STOP)     # 播了一部分被打断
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


async def _interrupt(ctx: _Ctx, engine: EngineSession, conversation: Conversation) -> None:
    """打断：停生成、清在途队列。调用前 state 一定是 THINKING 或 SPEAKING。"""
    trace = ctx.trace
    assert trace is not None
    trace.mark(TraceEvent.BARGE_IN)
    t0 = now()
    ctx.stop.set()                                            # 1. 置位：生成方看到它就停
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

    # 生成方是不是还在跑，问引擎自己，不看消费端读到哪了。
    generating = engine.generating
    synthesizing = engine.synthesizing
    t_stop = now()
    await engine.cancel()                                     # 端到端引擎在这里让服务端模型停下
    engine_stop_ms = round((now() - t_stop) * 1000, 1)
    if generating:
        trace.mark(TraceEvent.LLM_STOP)
    if synthesizing:
        trace.mark(TraceEvent.TTS_STOP)
    trace.mark(TraceEvent.QUEUE_CLEARED)
    trace.counts[TraceEvent.QUEUE_CLEARED] = n
    spoken, dropped = _split_spoken(ctx)
    trace.text["interrupt"] = {
        "stop_ms": round((now() - t0) * 1000, 1),             # 置位到两个 worker 都退出、引擎停止
        "engine_stop_ms": engine_stop_ms,
        "played_sec": round(ctx.played * PLAY_FRAME_SEC, 2),   # 打断之前实际播了多久
        "dropped_frames": n,
        "dropped_sec": round(n * PLAY_FRAME_SEC, 2),
        "llm_pending": generating,
        "tts_pending": synthesizing,
        "reply_spoken": spoken,
        "reply_dropped": dropped,
    }
    if trace.text.get("proactive"):
        if spoken:
            conversation.add_assistant(spoken)
    elif spoken or ctx.tool_log:
        if "asr_text" in trace.text:
            conversation.record(trace.text["asr_text"], spoken, ctx.tool_log)
        else:
            conversation.add_assistant(spoken)
    ctx.reply = ctx.player = None


# ---------------------------------------------------------------- 会话

async def run_session(source: AudioSource, sink: AudioSink, services: Services, config: SessionConfig, *,
                      prompt_source: PromptSource | None = None,
                      conversation: Conversation | None = None,
                      on_event: Callable[[str, TurnTrace | None], None] | None = None) -> list[TurnTrace]:
    """跑完一段连续的音频：里面有几句话就回复几次，播放中用户开口就打断。

    会话只依赖 Services 里的 vad、eot 和回合引擎（services.engine）。级联路线通过 prompt_source
    提供每轮提示词；端到端路线没有文本提示词，忽略它。

    返回每一轮的时间线。被打断的那一轮单独算一条记录，interrupted 为 True；
    插话之后的新回复是下一条记录。任何 worker 出错都会抛出来，不会假装成功。
    """
    guard = config.guard
    if (config.proactive.opener or config.proactive.backchannel) and not services.engine.supports_proactive:
        raise ValueError("单工端到端路线不支持主动开场和附和（proactive.opener / proactive.backchannel）")
    conversation = conversation if conversation is not None else Conversation()
    ctx = _Ctx()
    ep = Endpointer(config.min_speech_sec, config.min_silence_sec, config.max_utterance_sec)
    records: list[TurnTrace] = []
    source_done = False
    engine = services.engine.open_session(prompt_source=prompt_source, config=config)

    def step(kind: str, new_state: State | None) -> None:
        old = ctx.state
        if new_state is not None:
            ctx.state = new_state
        row = [round((now() - ctx.started) * 1000, 1), str(old), kind,
               str(new_state) if new_state is not None else ""]
        ctx.state_log.append(row)
        if new_state is not None and ctx.trace is not None:
            ctx.trace.text.setdefault("state_log", []).append(row)   # 这一轮自己的状态迁移，跟着这条日志走
        if on_event:
            on_event(kind, ctx.trace)

    def close_turn(*, interrupted: bool = False, aborted: bool = False, note: str | None = None) -> None:
        tr = ctx.trace
        assert tr is not None
        tr.text["frames_played"] = ctx.played                       # 这次回复实际播出的帧数
        tr.text["frames_produced"] = sum(n for _, n in ctx.sent_frames)   # 合成出来、放进下行队列的帧数
        ctx.sent_frames, ctx.played, ctx.tool_log, ctx.filler_frames = [], 0, [], 0
        if interrupted:
            tr.text["interrupted"] = True
        if aborted:
            tr.text["aborted"] = True
        if note is not None:
            tr.text["note"] = note
        tr.mark(TraceEvent.TURN_END)
        records.append(tr)
        ctx.trace = None
        ctx.pending_text = ""

    def watch(task: asyncio.Task) -> None:
        """worker 自己出错：通知状态机，不能吞掉。"""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            ctx.events.put_nowait(Event(EventKind.FAILED, data={"exc": exc}))

    def spawn(coro) -> asyncio.Task:
        """起一个 worker，并盯着它：自己出错要通知状态机。"""
        task = asyncio.create_task(coro)
        task.add_done_callback(watch)
        return task

    feeder: asyncio.Task | None = None
    listener: asyncio.Task | None = None
    opener_task: asyncio.Task | None = None
    vad = services.vad
    try:
        await engine.open()
        feeder = spawn(_feed(source, ctx))
        listener = spawn(_listen(ctx, vad, ep, engine, config, services.eot))
        if config.proactive.opener and prompt_source is not None:
            opener_task = spawn(_maybe_open(ctx, config.proactive.opener_delay_sec))

        while True:
            ev = await ctx.events.get()
            kind = ev.kind
            if kind == EventKind.SPEECH_START:
                await _stop_backchannel(ctx)
                ctx.heard_speech = True
                if ctx.state in (State.THINKING, State.SPEAKING):
                    # 思考期间（还没出声）又开口算「续说」：已经识别到的文本留给下一句拼接
                    trace = ctx.trace
                    assert trace is not None
                    pending = trace.text.get("asr_text", "") if ctx.played <= ctx.filler_frames else ""
                    trace.text.setdefault("state_log", []).append(
                        [round((now() - ctx.started) * 1000, 1), str(ctx.state), "barge_in", str(State.USER_SPEAKING)])
                    if on_event:
                        on_event("barge_in", trace)
                    await _interrupt(ctx, engine, conversation)
                    close_turn(interrupted=True)
                    ctx.pending_text = pending
                elif ctx.state == State.USER_SPEAKING:
                    # 端点检测器保证不会走到这里（判完上一段才会再判开口）。真发生了就按续说处理
                    trace = ctx.trace
                    assert trace is not None
                    pending = trace.text.get("partial_last", "")
                    close_turn(aborted=True, note="上一段还没判完就又开口，按续说处理")
                    ctx.pending_text = pending
                ctx.trace = ev.data["trace"]
                step(EventKind.SPEECH_START, State.USER_SPEAKING)
                if config.proactive.backchannel and services.backchannel is not None:
                    ctx.backchannel_index = 0
                    ctx.backchannel = spawn(_backchannel_loop(ctx, sink, services.backchannel, config))

            elif kind == EventKind.UTTERANCE_END:
                await _stop_backchannel(ctx)
                utterance: Utterance = ev.data["utterance"]
                trace = ctx.trace
                assert trace is not None
                utterance = await engine.prepare_utterance(utterance, trace=trace)
                text = utterance.text
                if text is not None:
                    prompt = ctx.pending_text + text
                    if ctx.pending_text:
                        trace.text["merged_prefix"] = ctx.pending_text
                    empty = not prompt.strip()
                else:
                    prompt = None
                    empty = not utterance.pcm
                if empty:
                    trace.text["note"] = ("没识别到内容，本轮不回复" if text is not None
                                          else "没有收到有效语音，本轮不回复")
                    step(EventKind.UTTERANCE_END_EMPTY, State.LISTENING)
                    close_turn()
                else:
                    ctx.sent_frames = []
                    ctx.played = 0
                    ctx.filler_frames = 0
                    ctx.stop = asyncio.Event()                 # 新的回复配一个新的标志位
                    reply_utterance = (Utterance(pcm=utterance.pcm, text=prompt, audio_emotion=utterance.audio_emotion)
                                       if prompt is not None else utterance)

                    def stream(should_stop, u=reply_utterance, tr=trace):
                        return engine.reply(u, trace=tr, config=config, conversation=conversation,
                                            should_stop=should_stop, tool_log=ctx.tool_log)

                    ctx.reply = spawn(_reply(ctx, stream, conversation))
                    ctx.player = spawn(_play(ctx, sink))
                    step(EventKind.UTTERANCE_END, State.THINKING)

            elif kind == EventKind.PROACTIVE_OPEN:
                if ctx.state == State.LISTENING and not ctx.heard_speech and prompt_source is not None:
                    turn_prompt = await prompt_source.opener(conversation.recent(config.history_turns))
                    if turn_prompt is not None:
                        trace = TurnTrace(next(ctx.turn_ids), session_start_sec=now() - ctx.started)
                        trace.mark(TraceEvent.TURN_START)
                        trace.text["proactive"] = True
                        ctx.trace = trace
                        ctx.sent_frames = []
                        ctx.played = 0
                        ctx.filler_frames = 0
                        ctx.stop = asyncio.Event()
                        def stream(should_stop, tp=turn_prompt, tr=trace):
                            return engine.reply_proactive(tp, trace=tr, config=config, conversation=conversation,
                                                          should_stop=should_stop, tool_log=ctx.tool_log)

                        ctx.reply = spawn(_reply(ctx, stream, conversation))
                        ctx.player = spawn(_play(ctx, sink))
                        step(EventKind.PROACTIVE_OPEN, State.THINKING)

            elif kind == EventKind.PLAY_FIRST:
                if ctx.state == State.THINKING:
                    step(EventKind.PLAY_FIRST, State.SPEAKING)
                else:
                    step(EventKind.PLAY_FIRST, None)

            elif kind == EventKind.PLAY_DONE:
                if ctx.state == State.SPEAKING:
                    # 播完了：生成早已结束，历史里写完整的一问一答
                    trace = ctx.trace
                    assert trace is not None
                    if trace.text.get("proactive"):
                        conversation.add_assistant(trace.text.get("reply_raw", ""))
                    elif "prompt" in trace.text:
                        conversation.record(trace.text["prompt"], trace.text.get("reply_raw", ""), ctx.tool_log)
                    elif trace.text.get("reply_raw"):
                        conversation.add_assistant(trace.text["reply_raw"])
                    ctx.guard_until = now() + guard.tail_sec     # 回声的尾音还没散，把关再留一会儿
                    step(EventKind.PLAY_DONE, State.LISTENING)
                else:
                    trace = ctx.trace
                    assert trace is not None
                    trace.text["note"] = "回复没有可播的音频"
                    if not trace.text.get("proactive") and ctx.tool_log and "prompt" in trace.text:
                        conversation.record(trace.text["prompt"], "", ctx.tool_log)
                    step(EventKind.NO_AUDIO, State.LISTENING)
                close_turn()
                ctx.reply = ctx.player = None

            elif kind == EventKind.CAPTURE_EOF:
                source_done = True
                step(EventKind.CAPTURE_EOF, None)

            elif kind == EventKind.FAILED:
                raise ev.data["exc"]

            else:
                step(kind, None)

            if source_done and ctx.state == State.LISTENING:
                # 正常走到头了。采集和 VAD 这两个 worker 如果在最后关头出了错，也要抛出来
                workers = [t for t in (feeder, listener) if t is not None]
                await asyncio.gather(*workers, return_exceptions=True)
                for task in workers:
                    if task.cancelled():
                        continue
                    exc = task.exception()
                    if exc is not None:
                        raise exc
                break
    finally:
        # 正常结束或出错：把所有还在跑的 worker 收掉，再关引擎和 Sink
        rest = [t for t in (ctx.reply, ctx.player, ctx.backchannel, opener_task, listener, feeder) if t is not None]
        for t in rest:
            t.cancel()
        await asyncio.gather(*rest, return_exceptions=True)
        await engine.close()
        await sink.close()

    return records
