"""用假服务测连续会话：VAD 端点、状态机、打断。不需要任何模型，也不依赖实时速度。

时间都是「虚拟」的：FakeVAD 按帧号判断有没有声，端点检测器按帧数判断静音够不够。
需要「回复正在播的时候用户插话」这种时序，就用一个会卡的 Sink 把播放挡住，
再用 on_event 回调让 Source 知道什么时候该往下产帧。
"""

import asyncio
from collections import defaultdict

import numpy as np
import pytest
from pydantic import BaseModel

from rawpipe.audio.format import FRAME_BYTES, PLAY_FRAME_SEC, SAMPLE_RATE
from rawpipe.core.config import BargeGuard, EOTPolicy, ProactiveSettings, SessionConfig
from rawpipe.dialog.agent import Agent
from rawpipe.dialog.cascade import PROACTIVE_PROMPT, CascadeEngine
from rawpipe.dialog.conversation import Conversation
from rawpipe.dialog.prompt import SpeechStyle, StaticPrompt, TurnPrompt
from rawpipe.dialog.session import run_session
from rawpipe.dialog.tools import Tool
from rawpipe.endpointing.vad import FakeVAD
from rawpipe.services.factory import Services
from rawpipe.services.llm import FakeLLM, ToolCall, ToolCallStarted
from rawpipe.services.stt import FakeSTT
from rawpipe.services.tts import FILLER_TEXT, Backchannel, FakeTTS, Filler

TEXT1 = "你好，请介绍一下你自己。"
TEXT2 = "那打断是怎么做的？"
REPLY = "你好。我是助手。再见。"          # 切成两句：「你好。」「我是助手。再见。」
SEC = 0.032                              # 一帧的时长


def frame(amp: int) -> bytes:
    """幅值为 amp 的帧。amp=0 是静音。"""
    return (amp * np.ones(FRAME_BYTES // 2, np.int16)).tobytes()


def nf(sec: float) -> int:
    return round(sec / SEC)


class ScriptedSTT(FakeSTT):
    """每次 finish() 按顺序返回下一段文本。"""

    def __init__(self, texts):
        super().__init__(cost_per_frame=0)
        self.texts = list(texts)

    async def finish(self) -> str:
        await asyncio.sleep(0.01)
        return self.texts.pop(0)


class FakeTwoPass:
    """假的离线识别（2-pass）：记下收到的音频，返回固定文本。"""

    kind = "fake"

    def __init__(self, text: str = ""):
        self.text = text
        self.pcms: list[bytes] = []

    async def recognize(self, pcm: bytes) -> str:
        await asyncio.sleep(0.005)
        self.pcms.append(pcm)
        return self.text


class TaggedTTS(FakeTTS):
    """第 N 句的音频用固定幅值 N×100 标记，播放端就能分辨这是第几句的声音。"""

    def __init__(self):
        super().__init__(synth_delay=0.01, sec_per_char=0.2)
        self.n_sentences = 0
        self.texts: list[str] = []
        self.speeds: list[float | None] = []

    async def synthesize(self, text: str, *, speed: float | None = None, should_stop=None):
        self.n_sentences += 1
        self.texts.append(text)
        self.speeds.append(speed)
        await asyncio.sleep(0.01)
        f = frame(self.n_sentences * 100)
        for _ in range(max(1, int(len(text) * self.sec_per_char / PLAY_FRAME_SEC))):
            if should_stop and should_stop():
                return
            yield f


class GateSink:
    """写到第 block_after 帧之后卡住，直到 release 被打开。block_after=None 表示不卡。"""

    sample_rate = SAMPLE_RATE

    def __init__(self, block_after: int | None = None):
        self.tags: list[int] = []          # 每一帧的句子编号
        self.begun: list[int] = []         # 每次 begin 收到的轮次编号
        self.block_after = block_after
        self.release = asyncio.Event()
        self.closed = False

    async def begin(self, turn_id: int) -> None:
        self.begun.append(turn_id)

    async def write(self, pcm: bytes) -> None:
        self.tags.append(int(np.frombuffer(pcm, np.int16)[0]) // 100)
        if self.block_after is not None and len(self.tags) >= self.block_after:
            await self.release.wait()

    async def close(self) -> None:
        self.closed = True


class Hook:
    """记住每种事件发生了几次，并让测试能等「第 n 次某种事件」。"""

    def __init__(self):
        self.counts: dict[str, int] = defaultdict(int)
        self.conds: dict[tuple[str, int], asyncio.Event] = defaultdict(asyncio.Event)

    def __call__(self, kind: str, trace) -> None:
        self.counts[kind] += 1
        self.conds[(kind, self.counts[kind])].set()

    async def wait(self, kind: str, n: int = 1) -> None:
        await asyncio.wait_for(self.conds[(kind, n)].wait(), 5)


def services(texts, reply: str = REPLY):
    llm = FakeLLM(reply=reply, first_token_delay=0.05, token_interval=0.005)
    return ScriptedSTT(texts), llm, TaggedTTS()


class Src:
    """把一个异步生成器包成 AudioSource（接口要求有 frames()）。"""

    def __init__(self, gen):
        self._gen = gen

    def frames(self):
        return self._gen


def go(source, segments, stt, llm, tts, sink, hook, guard=None, two_pass=None, eot=None,
       conversation=None, tools=(), filler=None, prompt_source=None, backchannel=None, **config_kw):
    """跑完一个会话，返回每一轮的日志（dict）。10 秒内没结束就当挂死。

    config_kw 是 SessionConfig 的字段；guard 单独传，替换整组防自打断的关口；tools 是这一轮能调用的工具。
    """
    if not hasattr(source, "frames"):
        source = Src(source)

    async def main():
        engine = CascadeEngine(stt=stt, llm=llm, tts=tts, agent=Agent(llm, tools), two_pass=two_pass,
                               filler=filler, backchannel=backchannel)
        services = Services(vad=FakeVAD(segments), engine=engine, eot=eot, backchannel=backchannel)
        config = SessionConfig(**{"min_silence_sec": 0.6, **config_kw})
        if guard is not None:
            config.guard = guard
        records = await asyncio.wait_for(
            run_session(source, sink, services, config,
                        prompt_source=prompt_source or StaticPrompt("你是语音助手。"),
                        conversation=conversation, on_event=hook), 10)
        return [r.to_dict() for r in records]

    return asyncio.run(main())


def frames_of(sentence: str) -> int:
    """TaggedTTS 给这句话产多少帧。"""
    return max(1, int(len(sentence) * 0.2 / PLAY_FRAME_SEC))


# ---------------------------------------------------------------- 端点驱动的多轮

def test_two_utterances_with_silence_between():
    """两句话中间隔 2 秒静音：恰好两轮，静音不产生第三轮。状态迁移和迁移表一致。"""
    hook = Hook()

    async def frames():
        for _ in range(nf(0.96)):                 # 第一句
            yield frame(3000)
        for _ in range(nf(2.0)):                  # 2 秒静音
            yield frame(0)
        await hook.wait("play_done", 1)           # 等第一句回复播完，用户才说第二句
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    start2 = (nf(0.96) + nf(2.0)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    conv = Conversation()
    records = go(frames(), [(0.0, 0.96), (start2, start2 + 0.96)], stt, llm, tts, GateSink(), hook,
                 conversation=conv)

    assert [r["asr_text"] for r in records] == [TEXT1, TEXT2]
    for r in records:
        assert "barge_in" not in r["events_ms"] and "play_last" in r["events_ms"]
        # 一轮里事件的先后：开口 → 第一个 partial → 最后一帧语音 → 判说完 → ASR 收尾 → 出声 → 播完
        names = list(r["events_ms"])
        order = ["speech_start", "asr_partial_first", "speech_stop", "endpoint", "asr_final",
                 "utterance_ready", "llm_first_token", "sentence_first", "tts_first_audio",
                 "play_first", "play_last", "turn_end"]
        assert [names.index(a) < names.index(b) for a, b in zip(order, order[1:])]
    first = records[0]["state_log"]
    assert [(row[1], row[2], row[3]) for row in first] == [
        ("听", "speech_start", "用户在说"),
        ("用户在说", "utterance_end", "思考中"),
        ("思考中", "play_first", "助手在说"),
        ("助手在说", "play_done", "听"),
    ]
    assert [(m["role"], m["content"]) for m in conv.messages] == [
        ("user", TEXT1), ("assistant", REPLY), ("user", TEXT2), ("assistant", REPLY)]


def test_turns_carry_explicit_session_offsets_and_stable_numbers():
    hook = Hook()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)
        await hook.wait("play_done", 1)
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    start2 = (nf(0.96) + nf(2.0)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    records = go(frames(), [(0.0, 0.96), (start2, start2 + 0.96)], stt, llm, tts, GateSink(), hook)

    assert [r["turn"] for r in records] == [1, 2]
    assert 0 <= records[0]["session_start_ms"] < records[1]["session_start_ms"]
    # 起点是真实开口帧，早于状态机收到 speech_start 的时刻，差不超过开口防抖
    detected = records[1]["state_log"][0][0]
    assert 0 <= detected - records[1]["session_start_ms"] <= 300


def test_capture_ends_mid_speech_is_treated_as_endpoint():
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)

    stt, llm, tts = services([TEXT1])
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook())
    assert len(records) == 1 and records[0]["asr_text"] == TEXT1
    assert "endpoint" in records[0]["events_ms"] and "play_last" in records[0]["events_ms"]


def test_short_burst_is_not_speech():
    """短于 min_speech 的响声不开口，也就不会有任何一轮。"""
    async def frames():
        for _ in range(3):                        # 96ms < 120ms
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    assert go(frames(), [(0.0, 0.096)], stt, llm, tts, GateSink(), Hook()) == []


def test_speech_that_ends_right_after_opening_still_records_speech_stop():
    """刚好达到 min_speech 就安静：确认开口的那一帧也是语音，必须写进 speech_stop。"""
    async def frames():
        for _ in range(4):                        # 4 帧 = 128ms，刚好达到 120ms 的开口防抖
            yield frame(3000)
        for _ in range(nf(1.0)):                  # 判说完的静音
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    records = go(frames(), [(0.0, 0.128)], stt, llm, tts, GateSink(), Hook())

    assert len(records) == 1
    events = records[0]["events_ms"]
    assert 0 <= events["speech_stop"] <= events["endpoint"] < 1000


def test_empty_transcript_does_not_reply():
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services(["   "])
    conv = Conversation()
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), conversation=conv)
    assert len(records) == 1 and "play_first" not in records[0]["events_ms"]
    assert "没识别到内容" in records[0]["note"]
    assert records[0]["state_log"][-1][1:] == ["用户在说", "utterance_end_empty", "听"]
    assert conv.messages == []


def test_two_pass_replaces_the_final_text():
    """2-pass：判说完后把整句音频交给离线模型，用它返回的文本回复；流式结果留在 asr_1pass。"""
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    two = FakeTwoPass("你好，请介绍一下你自己！")
    stt, llm, tts = services([TEXT1])
    conv = Conversation()
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), two_pass=two, conversation=conv)

    assert records[0]["asr_text"] == "你好，请介绍一下你自己！"
    assert records[0]["asr_1pass"] == TEXT1
    assert "asr_2pass" in records[0]["events_ms"] and "stt2" in records[0]["busy_ms"]
    assert len(two.pcms) == 1 and len(two.pcms[0]) > nf(0.96) * FRAME_BYTES   # 整句（含句中/句尾静音）
    assert [(m["role"], m["content"]) for m in conv.messages] == [
        ("user", "你好，请介绍一下你自己！"), ("assistant", REPLY)]


def test_two_pass_skipped_when_streaming_found_nothing():
    """流式结果为空（纯静音）时不跑第二遍：离线模型会把静音凭空认出字。"""
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    two = FakeTwoPass("没。")
    stt, llm, tts = services(["   "])
    conv = Conversation()
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), two_pass=two, conversation=conv)
    assert two.pcms == []
    assert "asr_1pass" not in records[0]
    assert conv.messages == []


def test_two_pass_empty_result_keeps_streaming_text():
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    two = FakeTwoPass("")
    stt, llm, tts = services([TEXT1])
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), two_pass=two)
    assert records[0]["asr_text"] == TEXT1
    assert "第二遍没有结果" in records[0]["asr_2pass_note"]


def test_sink_is_told_when_the_answer_starts():
    sink = GateSink()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, sink, Hook())

    assert sink.begun == [records[0]["turn"]]


def test_sink_is_closed_after_the_session():
    sink = GateSink()

    async def frames():
        yield frame(0)

    stt, llm, tts = services([TEXT1])
    go(frames(), [], stt, llm, tts, sink, Hook())
    assert sink.closed


# ---------------------------------------------------------------- 打断

def test_barge_in_stops_playback_and_clears_the_queue():
    """回复播到一半用户插话：旧的停、队列清干净、新回复完整播完、历史只写播出去的部分。"""
    hook = Hook()
    sink = GateSink(block_after=1)                # 旧回复播出第一帧之后，播放 worker 卡在这里

    async def frames():
        for _ in range(nf(0.96)):                 # 第一句
            yield frame(3000)
        for _ in range(nf(1.0)):                  # 静音 → 判说完 → 开始回复
            yield frame(0)
        await hook.wait("play_first", 1)
        await asyncio.sleep(0.3)                  # 等旧回复全部合成完、都在下行队列里
        for _ in range(nf(0.64)):                 # 用户插话
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 2)          # 新回复的第一帧
        sink.release.set()                        # 放开播放，让新回复播完
        await hook.wait("play_done", 1)          # 第一个播放 worker 是被取消的，不会发 play_done

    start2 = (nf(0.96) + nf(1.0)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    conv = Conversation()
    first, second = go(frames(), [(0.0, 0.96), (start2, start2 + 0.64)], stt, llm, tts, sink, hook,
                       conversation=conv)

    # 第一轮：被打断。LLM 已经说完了（被丢掉的是已合成、没播的音频）
    ev = first["events_ms"]
    assert ev["play_first"] < ev["barge_in"] <= ev["play_stop"] <= ev["queue_cleared"] <= ev["turn_end"]
    assert "llm_last_token" in ev and "tts_last_audio" in ev and "llm_stop" not in ev
    info = first["interrupt"]
    assert info["stop_ms"] < 50                                  # 置位到两个 worker 都退出
    total = sum(frames_of(s) for s in first["sentences"])
    assert info["dropped_frames"] == total - 1                  # 播了 1 帧，其余全清掉
    assert info["dropped_sec"] == pytest.approx(info["dropped_frames"] * PLAY_FRAME_SEC)
    assert info["reply_spoken"] == first["sentences"][0]         # 第一句已经开口播了
    assert info["reply_dropped"] == "".join(first["sentences"][1:])
    # 第二轮：插话之后的新回复，识别的是新问题，完整播完
    assert second["asr_text"] == TEXT2 and "barge_in" not in second["events_ms"]
    assert "play_last" in second["events_ms"] and second["interrupted"] is False
    # 播放端实际收到的帧：旧回复的第 1 帧，然后全是新回复的，一帧不多一帧不少
    assert sink.tags[0] == 1
    assert all(t > len(first["sentences"]) for t in sink.tags[1:])
    assert len(sink.tags) == 1 + sum(frames_of(s) for s in second["sentences"])
    # 历史：第一轮记「用户的话 + 实际播出去的那一句」，第二轮是完整的一问一答
    assert [(m["role"], m["content"]) for m in conv.messages] == [
        ("user", TEXT1), ("assistant", first["sentences"][0]), ("user", TEXT2), ("assistant", REPLY)]
    assert sink.closed


class ThreadLLM:
    """模拟真模型：生成跑在线程里，取消不了，只能靠 should_stop 自己退出；每一步 50ms。

    ends 记每次生成结束的时刻，steps 记每次生成了几步。用来检验停止开关是不是真的让线程提前退出了。
    """

    def __init__(self, reply: str = REPLY):
        self.reply = reply
        self.ends: list[float] = []
        self.steps: list[int] = []
        self.generating = False

    async def stream(self, messages, *, system_prompt, tools=(), context=None, should_stop=None):
        import time

        from rawpipe.core.tracing import now

        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def run():                               # 这段跑在线程里
            self.generating = True
            n = 0
            try:
                for ch in self.reply:
                    if should_stop and should_stop():
                        break
                    loop.call_soon_threadsafe(q.put_nowait, ch)
                    n += 1
                    time.sleep(0.05)
            finally:
                self.generating = False
                self.steps.append(n)
                self.ends.append(now())
                loop.call_soon_threadsafe(q.put_nowait, None)

        worker = asyncio.create_task(asyncio.to_thread(run))
        try:
            while True:
                ch = await q.get()
                if ch is None:
                    break
                yield ch
        except BaseException:
            worker.cancel()                      # 和真模型一样：线程取消不了，只能放弃等它
            raise
        await worker


def test_interrupt_stops_the_generation_thread():
    """停止开关必须让线程里的生成真正停下。

    标志位如果是一个置位后马上复位的布尔值，线程每一步才看一眼，就会错过：
    W2 实测时旧的 generate 一直跑到了 token 上限，2.6 秒后才退出，期间一直占着 GPU。
    """
    hook = Hook()
    sink = GateSink(block_after=1)

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)
        for _ in range(nf(0.64)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 2)
        sink.release.set()
        await hook.wait("play_done", 1)

    start2 = (nf(0.96) + nf(1.0)) * SEC
    stt, tts = ScriptedSTT([TEXT1, TEXT2]), TaggedTTS()
    llm = ThreadLLM()
    async def main():
        engine = CascadeEngine(stt=stt, llm=llm, tts=tts, agent=Agent(llm))
        records = await asyncio.wait_for(
            run_session(Src(frames()), sink,
                        Services(vad=FakeVAD([(0.0, 0.96), (start2, start2 + 0.64)]), engine=engine),
                        SessionConfig(min_silence_sec=0.6),
                        prompt_source=StaticPrompt("你是语音助手。"), on_event=hook), 5)
        return [r.events for r in records]

    events = asyncio.run(main())
    barge_at = events[0]["barge_in"]
    first_end = min(llm.ends)
    assert first_end - barge_at < 0.2                 # 一步 50ms：置位之后很快就该退出
    assert llm.steps[0] < len(REPLY)                  # 旧的生成没有跑完就停了
    assert llm.steps[1] == len(REPLY)                 # 新的生成完整跑完


def test_speech_during_thinking_merges_transcripts():
    """端点判早了，还没出声用户又接着说：取消回复，两段文本拼成一句，LLM 只调用一次。"""
    async def frames():
        for _ in range(nf(0.96)):                 # 第一段
            yield frame(3000)
        for _ in range(nf(0.7)):                  # 停顿 0.7s > min_silence(0.6)，被判成端点
            yield frame(0)
        for _ in range(nf(0.96)):                 # 用户接着说
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    start2 = (nf(0.96) + nf(0.7)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    conv = Conversation()
    records = go(frames(), [(0.0, 0.96), (start2, start2 + 0.96)], stt, llm, tts, GateSink(), Hook(),
                 conversation=conv)

    assert [r["interrupted"] for r in records] == [True, False]
    assert "play_first" not in records[0]["events_ms"]           # 还没出声就被取消
    assert "play_stop" not in records[0]["events_ms"]
    assert records[1]["prompt"] == TEXT1 + TEXT2
    assert records[1]["merged_prefix"] == TEXT1
    assert stt.texts == []                                        # 两段都做了收尾
    # LLM 只被调用了一次：续说后的一问一答
    assert [(m["role"], m["content"]) for m in conv.messages] == [
        ("user", TEXT1 + TEXT2), ("assistant", REPLY)]
    assert [row[2] for row in records[1]["state_log"]] == ["speech_start", "utterance_end", "play_first", "play_done"]


@pytest.mark.parametrize("amp,interrupted", [(50, False), (3000, True)])
def test_energy_gate_during_playback(amp, interrupted):
    """播放期间 VAD 说「有声」：帧能量很低（回声残留）不算插话，足够响才算。"""
    hook = Hook()
    sink = GateSink(block_after=1)       # 回复播出第一帧就卡住，保证后面的帧是在播放期间到的

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)
        await asyncio.sleep(0.3)                  # 等回复全部合成完
        for _ in range(nf(1.0)):                  # VAD 的脚本说这 1 秒是「有声」
            yield frame(amp)
        await asyncio.sleep(0.2)                   # 这些帧到的时候，回复确实还在播
        sink.release.set()                        # 放开播放，让回复播完
        await asyncio.sleep(0.3)

    start = (nf(0.96) + nf(1.0)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    records = go(frames(), [(0.0, 0.96), (start, start + 1.0)], stt, llm, tts, sink, hook)
    assert ("barge_in" in records[0]["events_ms"]) is interrupted
    assert len(records) == (2 if interrupted else 1)


def test_short_burst_during_playback_is_debounced():
    """播放期间 0.16 秒的有声：没到防抖门槛（0.3 秒），不算插话。"""
    hook = Hook()
    sink = GateSink(block_after=1)       # 回复播出第一帧就卡住，保证后面的帧是在播放期间到的

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)
        await asyncio.sleep(0.3)
        for _ in range(nf(0.16)):
            yield frame(3000)
        await asyncio.sleep(0.2)                   # 这些帧到的时候，回复确实还在播
        sink.release.set()                        # 放开播放，让回复播完
        await asyncio.sleep(0.3)

    start = (nf(0.96) + nf(1.0)) * SEC
    stt, llm, tts = services([TEXT1])
    records = go(frames(), [(0.0, 0.96), (start, start + 0.16)], stt, llm, tts, sink, hook)
    assert len(records) == 1 and "barge_in" not in records[0]["events_ms"]


def test_guard_can_be_disabled():
    """三层都关掉（None）：播放期间很安静的「有声」也会打断。"""
    hook = Hook()
    sink = GateSink(block_after=1)       # 回复播出第一帧就卡住，保证后面的帧是在播放期间到的

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)
        await asyncio.sleep(0.3)
        for _ in range(nf(0.16)):
            yield frame(50)
        await asyncio.sleep(0.2)                   # 这些帧到的时候，回复确实还在播
        sink.release.set()                        # 放开播放，让回复播完
        await asyncio.sleep(0.3)


    start = (nf(0.96) + nf(1.0)) * SEC
    stt, llm, tts = services([TEXT1, TEXT2])
    guard = BargeGuard(min_speech_sec=0.12, vad_threshold=None, min_dbfs=None)
    records = go(frames(), [(0.0, 0.96), (start, start + 0.16)], stt, llm, tts, sink, hook, guard)
    assert len(records) == 2 and "barge_in" in records[0]["events_ms"]


# ---------------------------------------------------------------- 出错不吞、不挂死

def test_source_crash_does_not_hang():
    class BrokenSource:
        async def frames(self):
            yield frame(3000)
            raise RuntimeError("mic lost")

    stt, llm, tts = services([TEXT1])
    with pytest.raises(RuntimeError, match="mic lost"):
        go(BrokenSource(), [(0.0, 5.0)], stt, llm, tts, GateSink(), Hook())


def test_sink_crash_surfaces():
    class BrokenSink(GateSink):
        async def write(self, pcm):
            raise RuntimeError("speaker gone")

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    with pytest.raises(RuntimeError, match="speaker gone"):
        go(frames(), [(0.0, 0.96)], stt, llm, tts, BrokenSink(), Hook())


def test_llm_crash_surfaces():
    class BrokenLLM:
        async def stream(self, messages, *, system_prompt, tools=(), context=None, should_stop=None):
            raise RuntimeError("llm down")
            yield ""

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)

    stt, _, tts = services([TEXT1])
    with pytest.raises(RuntimeError, match="llm down"):
        go(frames(), [(0.0, 0.96)], stt, BrokenLLM(), tts, GateSink(), Hook())


def test_prompt_timings_and_context_land_in_the_turn():
    from rawpipe.dialog.prompt import TurnPrompt

    class TimedPrompt:
        async def for_turn(self, user_text, recent, *, audio_emotion=None):
            return TurnPrompt("你是语音助手。", {"emotion": {"strategy": "sad"}},
                              {"emotion": 0.012, "memory": 0.003}, SpeechStyle(speed=0.92))

        async def opener(self, recent):
            return None

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    record = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), prompt_source=TimedPrompt())[0]
    assert record["busy_ms"]["emotion"] == pytest.approx(12.0, abs=0.1)
    assert record["busy_ms"]["memory"] == pytest.approx(3.0, abs=0.1)
    assert record["prompt_context"]["emotion"]["strategy"] == "sad"
    assert tts.speeds and set(tts.speeds) == {0.92}


def test_proactive_opener_speaks_first_when_user_is_silent():
    hook = Hook()

    class OpenerPrompt:
        def __init__(self, result):
            self.result = result
            self.opener_calls = 0

        async def for_turn(self, user_text, recent, *, audio_emotion=None):
            return TurnPrompt("你是语音助手。")

        async def opener(self, recent):
            self.opener_calls += 1
            return self.result

    async def frames():
        for _ in range(nf(0.5)):
            yield frame(0)
        await hook.wait("play_done", 1)

    stt, llm, tts = services([TEXT1], reply="嗨，今天怎么样？")
    prompt_source = OpenerPrompt(TurnPrompt("你是语音助手。", {"opener": True}))
    conv = Conversation()
    records = go(frames(), [], stt, llm, tts, GateSink(), hook, conversation=conv,
                 prompt_source=prompt_source,
                 proactive=ProactiveSettings(opener=True, opener_delay_sec=0.0))
    record = records[0]
    assert record["proactive"] is True and record["reply_raw"] == "嗨，今天怎么样？"
    assert record["prompt"] == PROACTIVE_PROMPT
    assert prompt_source.opener_calls == 1
    assert [m["role"] for m in conv.messages] == ["assistant"]
    assert conv.messages[0]["content"] == "嗨，今天怎么样？"


def test_proactive_opener_is_skipped_when_user_speaks_first():
    class OpenerPrompt:
        def __init__(self):
            self.opener_calls = 0

        async def for_turn(self, user_text, recent, *, audio_emotion=None):
            return TurnPrompt("你是语音助手。")

        async def opener(self, recent):
            self.opener_calls += 1
            return TurnPrompt("你是语音助手。")

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    prompt_source = OpenerPrompt()
    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(),
                 prompt_source=prompt_source,
                 proactive=ProactiveSettings(opener=True, opener_delay_sec=0.2))
    assert prompt_source.opener_calls == 0
    assert len(records) == 1 and not records[0].get("proactive")


def test_backchannel_plays_during_user_speech_and_is_traced():
    async def frames():
        for _ in range(nf(1.0)):
            yield frame(3000)
            await asyncio.sleep(0.01)
        for _ in range(nf(2.0)):
            yield frame(0)

    stt, llm, tts = services([TEXT1])
    clips = Backchannel(tts)
    record = go(frames(), [(0.0, 1.0)], stt, llm, tts, GateSink(), Hook(),
                 backchannel=clips,
                 proactive=ProactiveSettings(backchannel=True, backchannel_after_sec=0.0,
                                             backchannel_interval_sec=0.5))[0]
    assert record["backchannel"] >= 1
    assert any(text in ("嗯。", "嗯嗯。", "我在听。", "然后呢？") for text in tts.texts)
    assert record["reply_raw"]


def test_llm_receives_the_previous_turns():
    """对话历史由会话持有：第二次生成时，LLM 拿到的是第一次完整的一问一答。"""
    hook = Hook()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)
        await hook.wait("play_done", 1)
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    class SpyLLM(FakeLLM):
        def __init__(self):
            super().__init__(reply=REPLY, first_token_delay=0.01, token_interval=0.001)
            self.seen = []

        async def stream(self, messages, *, system_prompt, tools=(), context=None, should_stop=None):
            self.seen.append(list(messages[:-1]))
            async for ch in super().stream(messages, system_prompt=system_prompt, should_stop=should_stop):
                yield ch

    start2 = (nf(0.96) + nf(2.0)) * SEC
    stt, tts = ScriptedSTT([TEXT1, TEXT2]), TaggedTTS()
    llm = SpyLLM()
    go(frames(), [(0.0, 0.96), (start2, start2 + 0.96)], stt, llm, tts, GateSink(), hook)

    assert llm.seen[0] == []
    assert llm.seen[1] == [{"role": "user", "content": TEXT1}, {"role": "assistant", "content": REPLY}]


# ---------------------------------------------------------------- 开口前缓存从哪一帧开始喂

def amps(n: int, values: list[int]) -> list[tuple[int, float, bytes]]:
    """构造 n 帧的缓存，幅值按 values 给（不够的补最后一个值）。"""
    values = (values + [values[-1]] * n)[:n]
    return [(i, 0.0, frame(a)) for i, a in enumerate(values)]


def testutterance_start_walks_back_over_loud_frames():
    from rawpipe.dialog.session import utterance_start

    # 「等一等」的「等」字有一帧偏轻：判开口的位置落在它后面，往前找要把开头找回来
    pre = amps(20, [0, 0, 3000, 3000, 3000, 3000, 3000, 3000, 3000, 200, 3000, 3000])
    assert utterance_start(pre, at=10, level_db=-35) == 2

    # 开头之前是安静的，不算这句话
    pre = amps(20, [0, 0, 0, 3000])
    assert utterance_start(pre, at=3, level_db=-35) == 3

    # 开头之前是回声（很轻的声音），不能喂给识别
    pre = amps(20, [100] * 10 + [3000])
    assert utterance_start(pre, at=10, level_db=-35) == 10

    # 中间安静了 3 帧以上，才算断开
    pre = amps(20, [3000, 3000, 3000, 0, 0, 0, 3000])
    assert utterance_start(pre, at=6, level_db=-35) == 6


# ---------------------------------------------------------------- 句尾实体保护

def entity_frames():
    """0.96s 说话 → 2.2s 停顿 → 0.5s 说话 → 3s 静音。"""
    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.2)):
            yield frame(0)
        for _ in range(nf(0.5)):
            yield frame(3000)
        for _ in range(nf(3.0)):
            yield frame(0)
    return frames()


def test_entity_tail_holds_through_a_two_second_pause():
    """句尾是数字：2 秒静音不切，等过 2.2 秒停顿，整句只算一轮。"""
    start2 = (nf(0.96) + nf(2.2)) * SEC
    stt = FakeSTT(text="13800138000", cost_per_frame=0)
    llm = FakeLLM(reply=REPLY, first_token_delay=0.05, token_interval=0.005)
    records = go(entity_frames(), [(0.0, 0.96), (start2, start2 + 0.5)],
                 stt, llm, TaggedTTS(), GateSink(), Hook(),
                 min_silence_sec=2.0, entity_hold=True, entity_silence_sec=3.0)
    assert len(records) == 1
    assert records[0]["asr_text"] == "13800138000"
    assert "entity_hold" in records[0]["events_ms"]


def test_entity_hold_off_cuts_at_the_normal_threshold():
    """关掉实体保护：同样 2 秒阈值，2.2 秒停顿处就切了，变成两轮。"""
    start2 = (nf(0.96) + nf(2.2)) * SEC
    stt = FakeSTT(text="13800138000", cost_per_frame=0)
    llm = FakeLLM(reply=REPLY, first_token_delay=0.05, token_interval=0.005)
    records = go(entity_frames(), [(0.0, 0.96), (start2, start2 + 0.5)],
                 stt, llm, TaggedTTS(), GateSink(), Hook(),
                 min_silence_sec=2.0, entity_hold=False, entity_silence_sec=3.0)
    assert len(records) == 2
    assert all(r["asr_text"] == "13800138000" for r in records)


# ---------------------------------------------------------------- 语义端点模型（endpointing/eot.py 的接入）

class FakeEOT:
    """按固定概率回答「说完了」。记录每次判断时拿到的音频长度和语言。"""

    def __init__(self, prob: float):
        self.prob = prob
        self.calls: list[tuple[int, str]] = []

    def prob_end_of_turn(self, pcm: bytes, lang: str) -> float:
        self.calls.append((len(pcm), lang))
        return self.prob



def eot_frames(pause_sec: float, hook=None):
    """第一句 0.5 秒，停顿 pause_sec 秒（等第一轮回复播完），第二句 0.5 秒，最后 2 秒静音。"""
    async def frames():
        for _ in range(nf(0.5)):
            yield frame(3000)
        for _ in range(nf(pause_sec)):
            yield frame(0)
        if hook is not None:
            await hook.wait("play_done", 1)
        for _ in range(nf(0.5)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)
    return frames()


def test_eot_model_cuts_at_a_short_pause():
    """1 秒停顿短于 min_silence 2 秒，但模型说是句末：第一轮在停顿里就结束，后面的语音是第二轮。"""
    hook = Hook()
    eot = FakeEOT(0.9)
    start2 = 0.5 + 1.0
    stt, llm, tts = services([TEXT1, TEXT2])
    records = go(eot_frames(1.0, hook), [(0.0, 0.5), (start2, start2 + 0.5)],
                 stt, llm, tts, GateSink(), hook, min_silence_sec=2.0,
                 eot=eot, eot_policy=EOTPolicy(pause_sec=0.2, recheck_sec=0.25, threshold=0.5))
    assert [r["asr_text"] for r in records] == [TEXT1, TEXT2]
    assert all("eot_check" in r["events_ms"] for r in records)
    assert all(r["counts"]["eot_check"] >= 1 for r in records)
    assert all("barge_in" not in r["events_ms"] for r in records)
    assert eot.calls and eot.calls[0][0] > 0 and eot.calls[0][1] == "zh"


def test_eot_model_low_probability_waits_and_merges():
    """同样的 1 秒停顿，模型一直说没说完：两段语音并成一轮，不会提前切。"""
    eot = FakeEOT(0.1)
    start2 = 0.5 + 1.0
    stt, llm, tts = services([TEXT1])
    records = go(eot_frames(1.0), [(0.0, 0.5), (start2, start2 + 0.5)],
                 stt, llm, tts, GateSink(), Hook(), min_silence_sec=2.0,
                 eot=eot, eot_policy=EOTPolicy(pause_sec=0.2, recheck_sec=0.25, threshold=0.5))
    assert len(records) == 1
    assert records[0]["asr_text"] == TEXT1
    assert records[0]["counts"]["eot_check"] >= 3          # 停顿里反复问过
    assert len(records[0]["eot_checks"]) == records[0]["counts"]["eot_check"]


def test_eot_model_is_not_asked_before_pause_sec():
    """0.1 秒的短停顿还没到 --eot-pause（0.2 秒），不打扰模型。"""
    eot = FakeEOT(0.9)
    start2 = 0.5 + 0.1
    stt, llm, tts = services([TEXT1])
    records = go(eot_frames(0.1), [(0.0, 0.5), (start2, start2 + 0.5)],
                 stt, llm, tts, GateSink(), Hook(), min_silence_sec=2.0,
                 eot=eot, eot_policy=EOTPolicy(pause_sec=0.2, recheck_sec=0.25, threshold=0.5))
    assert len(records) == 1
    assert len(eot.calls) == 1                              # 只有最后那段 2 秒静音里问过；0.1 秒的停顿没触发
    assert records[0]["eot_checks"][0]["silence_sec"] >= 0.2
    assert records[0]["counts"]["eot_check"] == 1


def test_eval_entry_points_pass_the_endpoint_model_and_language(tmp_path):
    """回声评测和会话走同一个入口：services.eot、config 原样生效，不会被入口丢掉。"""
    from rawpipe.audio.sim import silence
    from rawpipe.evals import session as evals

    eot = FakeEOT(0.9)
    stt, llm, tts = services([TEXT1], reply="好。")
    question = silence(0.5) + frame(3000) * nf(0.5) + frame(0) * nf(2.5)
    engine = CascadeEngine(stt=stt, llm=llm, tts=tts, agent=Agent(llm), prompt_source=StaticPrompt("你是语音助手。"))
    services_ = Services(vad=FakeVAD([(0.5, 1.0)]), engine=engine, eot=eot)
    config = SessionConfig(lang="en", min_silence_sec=2.0, eot_policy=EOTPolicy(threshold=0.5))

    result = asyncio.run(evals.run_echo_control(services_, config, question, tmp_path, echo_db=None))

    assert result["turns"] == 1 and eot.calls[0][1] == "en"


# ---------------------------------------------------------------- 工具调用

class OrderArgs(BaseModel):
    order_id: str


def order_tool(order) -> Tool:
    return Tool("get_order", "按订单号查订单", OrderArgs, order)


class OrderTool:
    """把查到的订单号记下来，返回一个固定的订单状态。"""

    def __init__(self):
        self.order_ids: list[str] = []

    def __call__(self, args: OrderArgs):
        self.order_ids.append(args.order_id)
        return {"status": "已发货"}


def test_a_tool_call_precedes_the_reply_and_is_written_to_history():
    """回复之前先查订单：调用和结果进历史，时间线上有 tool_call、tool_result，回复照常播出。"""
    order = OrderTool()
    stt, tts = ScriptedSTT([TEXT1]), TaggedTTS()
    llm = FakeLLM(reply=REPLY, first_token_delay=0.05, token_interval=0.005,
                  calls=[ToolCall("get_order", {"order_id": "20261209001"})])
    conv = Conversation()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(), tools=[order_tool(order)],
                 conversation=conv)

    record = records[0]
    assert order.order_ids == ["20261209001"]
    names = list(record["events_ms"])
    chain = ["asr_final", "llm_first_token", "tool_call", "tool_result", "sentence_first", "play_first"]
    assert [names.index(a) < names.index(b) for a, b in zip(chain, chain[1:])]
    assert [{k: v for k, v in t.items() if k not in ("ms", "rejected")} for t in record["tools"]] == [
        {"name": "get_order", "arguments": {"order_id": "20261209001"}}]
    assert [(m["role"], m.get("content")) for m in conv.messages] == [
        ("user", TEXT1), ("assistant", ""), ("tool", '{"status": "已发货"}'), ("assistant", REPLY)]
    assert conv.messages[1]["tool_calls"][0]["function"]["name"] == "get_order"


def test_a_tool_call_plays_a_filler_before_the_answer():
    order = OrderTool()
    stt, tts = ScriptedSTT([TEXT1]), TaggedTTS()
    llm = FakeLLM(reply="好。", first_token_delay=0.05, token_interval=0.005,
                  calls=[ToolCall("get_order", {"order_id": "20261209001"})])

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    records = go(frames(), [(0.0, 0.96)], stt, llm, tts, GateSink(), Hook(),
                 tools=[order_tool(order)], filler=Filler(tts))

    record = records[0]
    assert tts.texts[0] == FILLER_TEXT                     # 第一段合成的是话术
    assert "tool_result" in record["events_ms"]
    assert record["frames_played"] > 0 and record["frames_produced"] > 0


class TalkThenCallLLM(FakeLLM):
    """先说一句话，再调用工具；拿到结果之后按 FakeLLM 的方式回复。"""

    async def stream(self, messages, *, system_prompt, tools=(), context=None, should_stop=None):
        if messages[-1]["role"] == "user":
            for ch in "我帮您查一下。":
                yield ch
            yield ToolCallStarted()
            yield ToolCall("get_order", {"order_id": "20261209001"})
            return
        async for item in super().stream(messages, system_prompt=system_prompt, tools=tools,
                                         context=context, should_stop=should_stop):
            yield item


def test_no_filler_when_the_model_has_already_started_talking():
    order = OrderTool()
    stt, tts = ScriptedSTT([TEXT1]), TaggedTTS()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(2.0)):
            yield frame(0)

    records = go(frames(), [(0.0, 0.96)], stt, TalkThenCallLLM(reply="好。", first_token_delay=0.05,
                                                               token_interval=0.005),
                 tts, GateSink(), Hook(), tools=[order_tool(order)], filler=Filler(tts))
    assert FILLER_TEXT not in tts.texts
    assert tts.texts[0] == "我帮您查一下。"
    assert "tool_result" in records[0]["events_ms"]


def test_barge_in_during_the_filler_keeps_the_question_for_continuation():
    """话术播出时用户插话：按「还没出声」处理，两段文本拼接，没播的答案丢掉。"""
    hook = Hook()
    sink = GateSink(block_after=1)                # 话术的第一帧之后卡住
    order = OrderTool()
    stt, llm, tts = services([TEXT1, TEXT2], reply="好。")
    llm.calls = [ToolCall("get_order", {"order_id": "20261209001"})]
    conv = Conversation()

    async def frames():
        for _ in range(nf(0.96)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 1)          # 话术开始播
        for _ in range(nf(0.64)):
            yield frame(3000)
        for _ in range(nf(1.0)):
            yield frame(0)
        await hook.wait("play_first", 2)
        sink.release.set()
        await hook.wait("play_done", 1)

    start2 = (nf(0.96) + nf(1.0)) * SEC
    records = go(frames(), [(0.0, 0.96), (start2, start2 + 0.64)], stt, llm, tts, sink, hook,
                 conversation=conv, tools=[order_tool(order)], filler=Filler(tts))

    assert records[0]["interrupted"] is True
    assert records[1]["prompt"] == TEXT1 + TEXT2 and records[1]["merged_prefix"] == TEXT1
    roles = [m["role"] for m in conv.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "user", "assistant", "tool", "assistant"]
    assert conv.messages[3]["content"] == FILLER_TEXT              # 话术作为播出去的话写进历史
    assert conv.messages[4]["content"] == TEXT1 + TEXT2 and conv.messages[-1]["content"] == "好。"
    assert set(sink.tags) == {1, 2} and sink.tags.count(2) == frames_of("好。")   # 旧答案一帧都没播
