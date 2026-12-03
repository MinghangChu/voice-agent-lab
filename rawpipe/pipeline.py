"""管道核心：上行、下行两个 asyncio.Queue，把 Source / STT / LLM / TTS / Sink 接起来。

    FileSource ──put──► [上行队列] ──get──► STT ──final──► LLM ──token──► 切句 ──句──► TTS ──put──► [下行队列] ──get──► FileSink
     (采集 worker)                   (识别 worker)                                              (回复 worker)                    (播放 worker)

四个 worker 并发运行，靠两个队列和 async generator 衔接：

  采集 worker  把采集到的帧打上入队时间，放进上行队列；音频放完时放一个 None 作为结束标记
  识别 worker  从上行队列取帧喂给 STT，partial 结果往下游吐；取到 None 后向 STT 要最终结果
  回复 worker  拿最终文本让 LLM 流式生成，边收 token 边切句，每切出一句就送 TTS，音频帧放入下行队列
  播放 worker  从下行队列取帧交给 Sink 播放

队列里的每个元素是 Item(入队时刻, 数据)。出队时用「现在 - 入队时刻」算排队时间，
用来区分「服务本身慢」和「在排队」。
"""

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator

from .sentence import SentenceSplitter
from .sinks import AudioSink
from .sources import AudioSource
from .tracing import TurnTrace


@dataclass
class Item:
    """队列里的一个元素。data=None 表示「这轮结束了」。"""
    t: float             # 入队时刻 (perf_counter)
    data: bytes | None


@dataclass
class STTResult:
    text: str
    is_final: bool


# ---------------------------------------------------------------- 四个 worker

async def _feed(frames: AsyncIterator[bytes], up: asyncio.Queue, trace: TurnTrace) -> None:
    """采集 worker：音频帧 -> 上行队列。"""
    try:
        async for frame in frames:
            trace.mark("frame_first")
            await up.put(Item(time.perf_counter(), frame))
        trace.mark("frame_last")               # 最后一帧已经采到 = 用户说完了
    finally:
        # 正常结束或者中途出错，都要给下游一个结束标记，否则识别 worker 会一直等
        await up.put(Item(time.perf_counter(), None))


async def _recognize(up: asyncio.Queue, stt, trace: TurnTrace) -> AsyncIterator[STTResult]:
    """识别 worker：上行队列 -> STT -> partial / final 结果。"""
    while True:
        item = await up.get()
        trace.wait("up", item.t)
        if item.data is None:
            trace.mark("up_eof")               # 上行队列清空，STT 已经吃到全部音频
            break
        t0 = time.perf_counter()
        text = await stt.feed(item.data)
        trace.busy("stt", time.perf_counter() - t0)
        if text:
            if "partial_first" not in trace.text:
                trace.mark("asr_partial_first")
                trace.text["partial_first"] = text
            yield STTResult(text, is_final=False)
    t0 = time.perf_counter()
    final = await stt.finish()
    trace.busy("stt", time.perf_counter() - t0)
    yield STTResult(final, is_final=True)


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


async def _reply(prompt: str, llm, tts, down: asyncio.Queue, trace: TurnTrace,
                split_kwargs: dict | None = None) -> None:
    """回复 worker：LLM -> 切句 -> TTS -> 下行队列。"""
    async for sent in _sentences(llm.stream(prompt), SentenceSplitter(**(split_kwargs or {})), trace):
        t0 = time.perf_counter()            # 这一句开始合成
        first_frame = True
        async for frame in tts.synthesize(sent):
            if first_frame:
                trace.mark("tts_first_audio")
                # 每句的纯合成耗时（不含 LLM），单位 ms
                trace.text.setdefault("tts_synth_ms", []).append(round((time.perf_counter() - t0) * 1000, 1))
                first_frame = False
            await down.put(Item(time.perf_counter(), frame))
    trace.mark("tts_last_audio")
    await down.put(Item(time.perf_counter(), None))


async def _play(down: asyncio.Queue, sink: AudioSink, trace: TurnTrace) -> None:
    """播放 worker：下行队列 -> Sink。"""
    while True:
        item = await down.get()
        trace.wait("down", item.t)
        if item.data is None:
            break
        trace.mark("play_first")
        await sink.write(item.data)
    trace.mark("play_last")


# ---------------------------------------------------------------- 一轮对话

async def run_turn(turn_id: int, source: AudioSource, stt, llm, tts, sink: AudioSink,
                   split_kwargs: dict | None = None) -> TurnTrace:
    """跑完一轮：用户说完一句话，助手回答并播完。返回这一轮的时间线。

    split_kwargs 传给切句器的参数（first_max / soft_min / max_len），用来调首句长度。
    """
    up: asyncio.Queue = asyncio.Queue()
    down: asyncio.Queue = asyncio.Queue()
    trace = TurnTrace(turn_id)
    trace.mark("turn_start")
    stt.reset()

    feeder = asyncio.create_task(_feed(source.frames(), up, trace))
    player = asyncio.create_task(_play(down, sink, trace))
    try:
        async for result in _recognize(up, stt, trace):
            if not result.is_final:
                continue
            trace.mark("asr_final")
            trace.text["asr_text"] = result.text
            trace.text["n_user_chars"] = len(result.text)
            if result.text.strip():
                await _reply(result.text, llm, tts, down, trace, split_kwargs)
            else:
                trace.text["note"] = "没识别到内容，本轮不回复"
                await down.put(Item(time.perf_counter(), None))
    except BaseException:
        # 主流程出错：把两个 worker 也收掉，避免它们互相等到天荒地老
        feeder.cancel()
        player.cancel()
        await asyncio.gather(feeder, player, return_exceptions=True)
        await sink.close()
        raise

    # 主流程走完了，但音频可能还在队列里没播完。等播放 worker 把剩下的播完再结束这一轮
    results = await asyncio.gather(feeder, player, return_exceptions=True)
    await sink.close()
    for r in results:
        # 某个 worker 自己挂了：把它的异常抛出来，不能假装这一轮成功了
        if isinstance(r, BaseException) and not isinstance(r, asyncio.CancelledError):
            raise r
    trace.mark("turn_end")
    return trace
