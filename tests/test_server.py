"""用假服务测浏览器通道（server/websocket.py）：网页、麦克风输入端、播放中打断、断线。不需要模型。

也不依赖浏览器：客户端就是 websockets 库本身，按网页的协议说话——先发 start，
再发二进制的麦克风帧，收二进制的回复和 JSON 的控制消息。
播放是按实时速度的（NetSink 和 FileSink 用同一个时钟），所以打断那一段会真的花零点几秒。
"""

import asyncio
import json
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError

from rawpipe.audio.format import FRAME_BYTES
from rawpipe.companion.models import FinishReport
from rawpipe.core.config import BargeGuard, SessionConfig
from rawpipe.core.tracing import load_traces
from rawpipe.dialog.agent import Agent
from rawpipe.dialog.cascade import CascadeEngine
from rawpipe.dialog.prompt import StaticPrompt, TurnPrompt
from rawpipe.endpointing.vad import FakeVAD
from rawpipe.server import websocket as server
from rawpipe.services.factory import Services
from rawpipe.services.llm import FakeLLM
from rawpipe.services.omni_engine import FakeOmniSimplexEngine
from rawpipe.services.stt import FakeSTT
from rawpipe.services.tts import FakeTTS

SEC = 0.032
LOUD = (5000 * np.ones(FRAME_BYTES // 2, np.int16)).tobytes()
QUIET = bytes(FRAME_BYTES)
REPLY = "你好。再见。"


def nf(sec: float) -> int:
    return round(sec / SEC)


def fake_services():
    stt = FakeSTT(cost_per_frame=0)                         # 每次 finish() 都返回同一句
    llm = FakeLLM(reply=REPLY, first_token_delay=0.01, token_interval=0.01)
    tts = FakeTTS(synth_delay=0.01, sec_per_char=0.2)       # 6 个字 -> 1.2 秒的哔声
    vad = FakeVAD([(1, 3), (4, 5)])                         # 按帧号算：第 1-3 秒是第一句，第 4-5 秒是插话
    return stt, llm, tts, vad


class FakeCompanion:
    def __init__(self):
        self.persona = SimpleNamespace(name="小满", voice=SimpleNamespace(speaker=None))
        self.finished = []

    async def for_turn(self, user_text, recent, *, audio_emotion=None) -> TurnPrompt:
        return TurnPrompt("你是小满。")

    async def finish(self, conversation, session) -> FinishReport:
        self.finished.append(session)
        return FinishReport("ok", memories=1, ms=1.0)


class FakeCompanionBackend:
    def __init__(self):
        self.opened = []
        self.companion = FakeCompanion()

    def open(self, user_id, persona_id=None):
        self.opened.append((user_id, persona_id))
        return self.companion


def open_server(services, tmp_path, two_pass=None, companion=None):
    stt, llm, tts, vad = services
    engine = CascadeEngine(stt=stt, llm=llm, tts=tts, agent=Agent(llm), two_pass=two_pass,
                           prompt_source=None if companion is not None else StaticPrompt("你是语音助手。"),
                           companion=companion)
    services = Services(vad=vad, engine=engine)
    config = SessionConfig(
        min_silence_sec=0.7,      # 这条测试测传输和打断，不测端点阈值
        guard=BargeGuard(min_speech_sec=0.2, vad_threshold=None, min_dbfs=None, tail_sec=0.0))
    snapshot = {"session": config.model_dump(mode="json"), "services": {"fake": True}}
    return server.start("127.0.0.1", 0, services, config, out=tmp_path, config_snapshot=snapshot)


async def send_frames(ws, frame: bytes, n: int) -> None:
    """按大约 10 倍实时速度发。一口气全发会超出这台机器的 TCP 接收窗口，后面的帧要等很久才到，
    测出来的时序就不对了（浏览器是按实时速度发的，不会有这个问题）。"""
    for _ in range(n):
        await ws.send(frame)
        await asyncio.sleep(0.003)


async def read_until(ws, pred) -> list:
    """收到满足条件的消息为止，返回路上收到的全部消息。二进制记成字符串 'audio'。"""
    got = []

    async def one() -> None:
        msg = await ws.recv()
        got.append("audio" if isinstance(msg, bytes) else json.loads(msg))

    while True:                                   # 整个过程限时 10 秒，卡住了就报超时
        await asyncio.wait_for(one(), 10)
        if pred(got[-1]):
            return got


def http_get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.headers["Content-Type"], r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers["Content-Type"], e.read()


def test_mic_source_reframes_odd_chunks():
    """浏览器送来的块不一定是整帧：攒够一帧才产出，结束时不足一帧的尾巴丢掉。"""
    async def main():
        pcm = bytes(range(256)) * 12            # 3072 字节 = 3 帧
        mic = server.MicSource()
        at = 0
        for size in (1000, 100, 1000, 929, 3):  # 零碎的块
            mic.push(pcm[at:at + size])
            at += size
        mic.end()
        frames = [f async for f in mic.frames()]
        # 一共 3032 字节：2 个整帧 + 984 字节的尾巴
        assert frames == [pcm[:FRAME_BYTES], pcm[FRAME_BYTES:2 * FRAME_BYTES]]

    asyncio.run(main())


def test_page_is_served(tmp_path):
    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            status, ctype, body = await asyncio.to_thread(http_get, f"http://127.0.0.1:{port}/")
            assert (status, ctype) == (200, "text/html; charset=utf-8")
            assert body == server.PAGE.read_bytes() and b"AudioWorkletProcessor" in body
            status, _, _ = await asyncio.to_thread(http_get, f"http://127.0.0.1:{port}/nope")
            assert status == 404
    asyncio.run(main())


def test_companion_session_uses_the_user_id_and_finishes(tmp_path):
    backend = FakeCompanionBackend()

    async def main():
        async with open_server(fake_services(), tmp_path, companion=backend) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000,
                                          "user_id": "u1", "persona": "xiaoman"}))
                await send_frames(ws, QUIET, 32)
                await send_frames(ws, LOUD, 62)
                await send_frames(ws, QUIET, 22)
                await read_until(ws, lambda m: m == "audio")
                await ws.send(json.dumps({"type": "end"}))
                await read_until(ws, lambda m: m == {"type": "done"})

    asyncio.run(main())
    assert backend.opened == [("u1", "xiaoman")]
    assert backend.companion.finished[0].user_id == "u1"
    assert backend.companion.finished[0].turns == 1


def test_reply_and_barge_in(tmp_path):
    """一句话 -> 回复 -> 回复还在播的时候插话 -> 收到 stop 和被打断的标记 -> 新回复 -> 关麦 -> done。

    FakeVAD 只看帧号：第 32-93 帧是第一句，第 125-155 帧是插话，其余都是静音。
    判说完要 0.7 秒静音（22 帧），播放期间要连续 0.2 秒有声（7 帧）才算插话。
    """
    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, QUIET, 32)
                await send_frames(ws, LOUD, 62)           # 第一句
                await send_frames(ws, QUIET, 22)          # 到第 115 帧，刚好判说完
                got = await read_until(ws, lambda m: m == "audio")
                assert {"type": "asr", "text": FakeSTT().text} in got
                start = next(i for i, m in enumerate(got) if isinstance(m, dict) and m.get("type") == "audio_start")
                assert got[start] == {"type": "audio_start", "turn": 1}
                assert start < got.index("audio")             # 第一帧音频之前先告诉网页这是哪一轮

                # 回复正在播（哔声 1.2 秒）。把帧号续到第 185 帧：静音、插话、静音
                await send_frames(ws, QUIET, 9)
                await send_frames(ws, LOUD, 31)           # 插话：第 125-155 帧
                await send_frames(ws, QUIET, 30)
                await ws.send(json.dumps({"type": "end"}))             # 关麦：剩下的回复播完就结束
                got = await read_until(ws, lambda m: m == {"type": "stop"})
                states = [(m["event"], m["from"], m["to"]) for m in got if isinstance(m, dict) and m["type"] == "state"]
                assert ("barge_in", "助手在说", "用户在说") in states
                cut = next(m for m in got if isinstance(m, dict) and m["type"] == "reply")
                assert cut["interrupted"] is True and cut["text"].startswith("你好")

                got = await read_until(ws, lambda m: m == {"type": "done"})
                assert "audio" in got                              # 插话之后的新回复
                full = next(m for m in got if isinstance(m, dict) and m["type"] == "reply")
                assert full == {"type": "reply", "text": REPLY, "interrupted": False}
                await ws.wait_closed()
                assert ws.close_code == 1000                      # 服务器正常收尾后主动关闭

        (out,) = (tmp_path / "live").iterdir()
        assert {p.name for p in out.iterdir()} == {"trace.jsonl", "reply.wav", "mic.wav", "session.json"}
        traces = load_traces(out / "trace.jsonl")
        assert len(traces) == 2
        assert traces[0]["interrupted"] is True and traces[0]["interrupt"]["dropped_frames"] > 0
        assert traces[1].get("interrupted") is False
        session = json.loads((out / "session.json").read_text(encoding="utf-8"))
        assert session["end_reason"] == "completed" and session["turns"] == 2
        assert session["config"]["session"]["min_silence_sec"] == 0.7
        assert session["system"]["version"]
    asyncio.run(main())


def test_two_pass_text_is_sent_to_the_page(tmp_path):
    """--asr-2pass：网页收到的 asr 消息和回复都基于第二遍的文本，trace 里留着第一遍。"""
    class TwoPass:
        async def recognize(self, pcm: bytes) -> str:
            assert pcm
            return "二遍文本"

    async def main():
        async with open_server(fake_services(), tmp_path, two_pass=TwoPass()) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, QUIET, 32)
                await send_frames(ws, LOUD, 62)           # 第一句
                await send_frames(ws, QUIET, 22)          # 判说完
                got = await read_until(ws, lambda m: m == "audio")
                assert {"type": "asr", "text": "二遍文本"} in got
                await ws.send(json.dumps({"type": "end"}))
                await read_until(ws, lambda m: m == {"type": "done"})
    asyncio.run(main())

    (out,) = (tmp_path / "live").iterdir()
    trace = load_traces(out / "trace.jsonl")[0]
    assert trace["asr_text"] == "二遍文本" and trace["asr_1pass"] == FakeSTT().text


def test_browser_clock_sync_and_timing_land_in_the_turn(tmp_path):
    """网页对时后回传两个时刻，服务器把它们写进对应轮次；换算是网页做的，服务器只校验并落盘。"""
    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, QUIET, 32)
                await send_frames(ws, LOUD, 62)
                await send_frames(ws, QUIET, 22)
                got = await read_until(ws, lambda m: m == "audio")
                start = next(m for m in got if isinstance(m, dict) and m.get("type") == "audio_start")

                sent_at = time.perf_counter()
                await ws.send(json.dumps({"type": "sync", "id": 7, "t": sent_at}))
                got = await read_until(ws, lambda m: isinstance(m, dict) and m.get("type") == "sync_reply")
                reply = next(m for m in got if isinstance(m, dict) and m.get("type") == "sync_reply")
                assert reply["id"] == 7 and reply["client_t"] == sent_at
                assert reply["server_recv"] <= reply["server_send"]

                net = time.perf_counter()
                await ws.send(json.dumps({"type": "timing", "turn": start["turn"], "net_first_recv": net,
                                          "play_begin": net + 0.05, "rtt_ms": 1.2}))
                await ws.send(json.dumps({"type": "end"}))
                await read_until(ws, lambda m: m == {"type": "done"})
    asyncio.run(main())

    (out,) = (tmp_path / "live").iterdir()
    trace = load_traces(out / "trace.jsonl")[0]
    diff = trace["events_ms"]["play_begin"] - trace["events_ms"]["net_first_recv"]
    assert abs(diff - 50.0) < 0.2
    assert trace["browser_rtt_ms"] == 1.2


def test_end_without_speech_closes_cleanly(tmp_path):
    """开麦之后一句话都没说就关麦：不发回复，但照样发 done 并关掉连接。"""
    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, QUIET, 5)
                await ws.send(json.dumps({"type": "end"}))
                assert await ws.recv() == json.dumps({"type": "done"})
                await ws.wait_closed()
                assert ws.close_code == 1000
    asyncio.run(main())


def test_start_timeout_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "START_TIMEOUT", 0.05)

    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.wait_closed()

    asyncio.run(main())

    (record,) = list((tmp_path / "live").glob("*/session.json"))
    session = json.loads(record.read_text(encoding="utf-8"))
    assert session["end_reason"] == "start_timeout" and session["turns"] == 0


def test_one_browser_at_a_time_and_release_on_disconnect(tmp_path):
    """已经有一个浏览器在对话时，第二个收到 busy。第一个直接断线（没有发 end）之后，锁要放开。"""
    async def main():
        async with open_server(fake_services(), tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as first:
                await first.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(first, LOUD, 5)
                msg = None
                try:
                    async with connect(f"ws://127.0.0.1:{port}") as second:
                        msg = json.loads(await second.recv())       # 先收到 busy，接着被服务器关闭
                except ConnectionClosedError:
                    pass
                assert msg == {"type": "busy"}

            for _ in range(100):                         # 断线后服务器要一点时间写 session.json
                records = list((tmp_path / "live").glob("*/session.json"))
                if records:
                    break
                await asyncio.sleep(0.01)
            assert len(records) == 1
            session = json.loads(records[0].read_text(encoding="utf-8"))
            assert session["end_reason"] == "browser_gone"

            async def reopen():
                """断线到服务器发现之间有一点时间，所以重试几回。"""
                for _ in range(50):
                    try:
                        ws = await connect(f"ws://127.0.0.1:{port}")
                        await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                        await ws.send(json.dumps({"type": "end"}))         # 开麦、立刻关麦
                        msg = json.loads(await asyncio.wait_for(ws.recv(), 2))
                    except ConnectionClosedError as e:  # 收到 busy 之后服务器主动关闭，recv 可能直接抛出来
                        assert e.rcvd is not None and e.rcvd.code == 1013
                        msg = {"type": "busy"}
                        await asyncio.sleep(0.05)
                        continue
                    if msg != {"type": "busy"}:
                        return ws, msg
                    await ws.close()
                    await asyncio.sleep(0.05)
                raise AssertionError("断开之后还一直 busy")

            ws, msg = await reopen()
            assert msg == {"type": "done"}                       # 开麦、立刻关麦
            await ws.wait_closed()
    asyncio.run(main())


def test_the_page_is_told_which_tools_were_called():
    from rawpipe.core.tracing import TurnTrace

    outbox: asyncio.Queue = asyncio.Queue()
    on_event = server.page_events(outbox)
    trace = TurnTrace(0)
    trace.events["turn_start"] = 0.0
    trace.text["state_log"] = [[0, "思考中", "play_done", "听"]]
    trace.text["tools"] = [{"name": "get_order", "arguments": {"order_id": "20261209001"}, "ms": 0.0}]
    on_event("play_done", trace)
    messages = []
    while not outbox.empty():
        messages.append(json.loads(outbox.get_nowait()[1]))
    assert {"type": "tools", "items": [{"name": "get_order", "arguments": {"order_id": "20261209001"},
                                       "rejected": False}]} in messages

def test_route2_websocket_session_sends_audio_without_asr_message(tmp_path):
    """路线 2：网页通道不依赖 ASR；判说完后直接播端到端模型的回复音频，不发送 asr 消息。"""
    async def main():
        chat = Services(vad=FakeVAD([(1, 3)]), engine=FakeOmniSimplexEngine(reply="你好。"))
        config = SessionConfig(
            min_silence_sec=0.7,
            guard=BargeGuard(min_speech_sec=0.2, vad_threshold=None, min_dbfs=None, tail_sec=0.0))
        async with server.start("127.0.0.1", 0, chat, config, out=tmp_path,
                                config_snapshot={"session": config.model_dump(mode="json")}) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, QUIET, 32)
                await send_frames(ws, LOUD, 62)
                await send_frames(ws, QUIET, 22)
                got = await read_until(ws, lambda m: m == "audio")
                assert not any(isinstance(m, dict) and m.get("type") == "asr" for m in got)
                await ws.send(json.dumps({"type": "end"}))
                got = await read_until(ws, lambda m: m == {"type": "done"})
                assert {"type": "reply", "text": "你好。", "interrupted": False} in got
    asyncio.run(main())

    (out,) = (tmp_path / "live").iterdir()
    trace = load_traces(out / "trace.jsonl")[0]
    assert trace["reply_raw"] == "你好。" and "asr_text" not in trace


def open_duplex_server(tmp_path):
    from rawpipe.services.edgein_engine import FakeDuplexEngine
    from rawpipe.services.factory import DuplexServices
    engine = FakeDuplexEngine(reply="你好。", reply_sec=0.2)
    config = SessionConfig()
    snapshot = {"session": config.model_dump(mode="json"), "services": {"fake": True, "route": "e2e-duplex"}}
    return server.start_duplex("127.0.0.1", 0, DuplexServices(engine=engine, vad=None), config,
                               out=tmp_path, config_snapshot=snapshot)


def test_duplex_browser_session_streams_reply_and_writes_trace(tmp_path):
    async def main():
        async with open_duplex_server(tmp_path) as srv:
            port = srv.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as ws:
                await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
                await send_frames(ws, LOUD, 4)
                await ws.send(json.dumps({"type": "end"}))
                got = await read_until(ws, lambda m: m == {"type": "done"})
                assert "audio" in got
                assert any(isinstance(m, dict) and m.get("type") == "reply"
                           and m.get("text") == "你好。" and m.get("interrupted") is False for m in got)
                assert any(isinstance(m, dict) and m.get("type") == "state"
                           and m.get("to") == "用户在说" for m in got)
                await ws.wait_closed()
                assert ws.close_code == 1000

        (out,) = (tmp_path / "live").iterdir()
        assert {p.name for p in out.iterdir()} == {"trace.jsonl", "reply.wav", "mic.wav", "session.json"}
        traces = load_traces(out / "trace.jsonl")
        assert len(traces) == 1 and traces[0]["reply_raw"] == "你好。"
        session = json.loads((out / "session.json").read_text(encoding="utf-8"))
        assert session["end_reason"] == "completed" and session["turns"] == 1

    asyncio.run(main())
