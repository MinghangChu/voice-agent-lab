"""浏览器版的输入输出：一条 WebSocket 连接 = 一次连续会话。

服务器没有声卡，麦克风和扬声器都在你自己的电脑上（浏览器里）：

    浏览器麦克风 ──16k/16bit/单声道，每帧 32ms──► MicSource ─┐
                                                            ├─► run_session（dialog/session.py）
    浏览器扬声器 ◄──24k/16bit/单声道，每帧 20ms── NetSink ◄──┘

协议（同一条连接）：
    上行  文本    {"type": "start", "sample_rate": 16000}   开麦之后发，会话从这条开始
          二进制                                     麦克风 PCM，16bit 小端、单声道
          文本    {"type": "end"}                     关麦。手头的回复播完后会话结束
    下行  文本    {"type": "state", ...}              每一次状态迁移
          文本    {"type": "asr", "text": ...}        判说完时的识别结果（端到端路线没有这一步）
          文本    {"type": "reply", "text": ..., "interrupted": ...}
          二进制                                     回复的 PCM
          文本    {"type": "stop"}                    打断了：让浏览器清掉没播的音频
          文本    {"type": "done"}                    会话结束，服务器随后关闭连接

同一时刻只服务一个浏览器：模型只加载一份，GPU 只有一块。

计时口径和文件版一样，但都是服务器这一侧的时刻：play_first 是「这一帧发给浏览器」的时刻，
听到的时刻还要加上网络往返和浏览器的缓冲（网页里是 80ms），这部分没算进去。
"""

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Headers, Response

from ..audio.format import FRAME_BYTES, SAMPLE_RATE, SAMPLE_WIDTH, WaveWriter, resample, write_wav
from ..audio.sources import sleep_until
from ..companion.models import SessionInfo
from ..core.config import SessionConfig
from ..core.tracing import (
    EndReason,
    SessionRecord,
    TraceEvent,
    TraceWriter,
    TurnTrace,
    format_session_table,
    now,
    system_info,
    write_session_record,
)
from ..dialog.conversation import Conversation
from ..dialog.duplex_session import run_duplex_session
from ..dialog.session import EventKind, Item, run_session
from ..services.factory import DuplexServices, Services, open_prompt_source

PAGE = Path(__file__).parent / "web" / "index.html"
START_TIMEOUT = 30.0      # 连上之后多久不发 start 就断开


class BrowserGone(Exception):
    """浏览器没有发 end 就断线了。"""


# ---------------------------------------------------------------- 输入、输出端

class MicSource:
    """浏览器麦克风。实现 AudioSource 接口（只有 frames()）。

    网络送来的块不一定是整帧：先攒够 FRAME_BYTES 再产出一帧，剩下的留给下一个块。
    frames() 结束时不足一帧的尾巴丢掉。
    """

    def __init__(self) -> None:
        self.q: asyncio.Queue = asyncio.Queue()
        self.buf = b""
        self.heard: list[bytes] = []        # 收到的每一帧，存成 mic.wav 可以直接听

    def push(self, pcm: bytes) -> None:
        self.q.put_nowait(Item(now(), pcm))

    def end(self) -> None:
        self.q.put_nowait(Item(now(), None))

    async def frames(self):
        while True:
            item = await self.q.get()
            if item.data is None:
                return
            self.buf += item.data
            while len(self.buf) >= FRAME_BYTES:
                frame, self.buf = self.buf[:FRAME_BYTES], self.buf[FRAME_BYTES:]
                self.heard.append(frame)
                yield frame


class NetSink:
    """把下行音频发给浏览器。实现 AudioSink 接口。

    和 FileSink 用同一个时钟：write() 立刻把这一帧交给发送任务，然后睡到它「播完」的时刻。
    服务器按实时速度放帧，浏览器那边只要留一点缓冲就能连续播放，
    下行队列的堆积情况也和一个真实的声卡一致。

    发送任务和播放 worker 是分开的：打断时播放 worker 被取消，不会打断到一半的 WebSocket 发送。
    所有下行消息（音频、状态、stop）都经过同一个 outbox，所以它们的先后顺序不会乱。
    """

    def __init__(self, outbox: asyncio.Queue, sample_rate: int, reply_path: Path):
        self.outbox = outbox
        self.sample_rate = sample_rate
        self.path = reply_path
        self._writer: WaveWriter | None = None
        self._play_at = 0.0   # 「已播完」的帧在时间轴上走到哪里

    async def begin(self, turn_id: int) -> None:
        # 先于这一轮的第一帧答案音频进入 outbox，发送顺序由同一个队列保证。
        self.outbox.put_nowait(("text", json.dumps({"type": "audio_start", "turn": turn_id})))

    async def write(self, pcm: bytes) -> None:
        if self._writer is None:
            self._writer = WaveWriter(self.path, self.sample_rate)
            self._play_at = now()
        self._writer.write(pcm)
        self.outbox.put_nowait(("audio", pcm))
        self._play_at = max(self._play_at, now())
        await sleep_until(self._play_at + len(pcm) / SAMPLE_WIDTH / self.sample_rate)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


# ---------------------------------------------------------------- 一条连接

def page_events(outbox: asyncio.Queue):
    """把状态机的每一次迁移翻译成给网页的消息。用法和 cli.live_printer 一样：on_event=..."""
    def send(msg: dict) -> None:
        outbox.put_nowait(("text", json.dumps(msg, ensure_ascii=False)))

    def on_event(kind: str, trace: TurnTrace | None) -> None:
        log = trace.text.get("state_log") if trace is not None else None
        if not log or log[-1][2] != kind:        # 没有引起状态变化的事件不发
            return
        _, old, _, new = log[-1]
        send({"type": "state", "event": kind, "from": old, "to": new})
        if kind == EventKind.UTTERANCE_END and "asr_text" in trace.text:
            send({"type": "asr", "text": trace.text["asr_text"]})
        if kind in (EventKind.PLAY_DONE, EventKind.BARGE_IN) and trace.text.get("reply_raw"):
            send({"type": "reply", "text": trace.text["reply_raw"],
                  "interrupted": kind == EventKind.BARGE_IN})
        if kind in (EventKind.PLAY_DONE, EventKind.BARGE_IN) and trace.text.get("tools"):
            send({"type": "tools", "items": [{"name": t["name"], "arguments": t["arguments"],
                                              "rejected": t.get("rejected", False)}
                                             for t in trace.text["tools"]]})
        if kind == EventKind.BARGE_IN:
            # 这里返回之后，状态机才会取消播放 worker 并清队列，所以之后不会再有这次的音频进来。
            # 先发的音频网页照常收到，收到 stop 之后一起清掉
            send({"type": "stop"})
    return on_event


async def _send_loop(ws, outbox: asyncio.Queue) -> None:
    """唯一往浏览器写东西的地方。outbox 里的元素是 (类型, 内容)，类型 None 表示结束。"""
    while True:
        kind, payload = await outbox.get()
        if kind is None:
            return
        try:
            if kind == "audio":
                await ws.send(payload, text=False)
            else:
                await ws.send(payload, text=True)
        except ConnectionClosed:
            return


async def _receive(ws, mic: MicSource, outbox: asyncio.Queue, on_timing=None) -> None:
    """收麦克风音频和网页的控制消息，一直收到连接断开为止（关麦之后还要靠它发现断线）。"""
    rate = SAMPLE_RATE
    async for msg in ws:
        received = now()
        if isinstance(msg, bytes):
            if rate != SAMPLE_RATE:
                # 浏览器的采样率不是 16k 时的兜底：逐块重采样（块与块的交界上有一点滤波器的边界效应）
                msg = np.round(resample(np.frombuffer(msg, np.int16), rate, SAMPLE_RATE)).astype(np.int16).tobytes()
            mic.push(msg)
            continue
        cmd = json.loads(msg)
        kind = cmd.get("type")
        if kind == "start":
            rate = int(cmd.get("sample_rate", SAMPLE_RATE))
        elif kind == "end":
            mic.end()
        elif kind == "sync" and "id" in cmd and "t" in cmd:
            # 对时回复和音频走同一个 outbox，网页那边的先后顺序才可靠。
            outbox.put_nowait(("text", json.dumps({
                "type": "sync_reply", "id": cmd["id"], "client_t": cmd["t"],
                "server_recv": received, "server_send": now(),
            })))
        elif kind == "timing" and on_timing is not None:
            on_timing(cmd)


async def _one_session(ws, services: Services, config: SessionConfig, out: Path, *,
                       config_snapshot: dict | None = None, default_user: str = "local",
                       speaker_locked: bool = False,
                       on_event=None) -> list[TurnTrace]:
    """跑完一次会话：等 start，收音频，回复，发 done。返回每一轮的时间线。

    不管正常结束、断线、超时还是出错，都写已产生的轨迹和 session.json；断线时正在进行的轮次
    没有 turn_end，按未完结参与后续指标。
    """
    out.mkdir(parents=True, exist_ok=True)
    started_dt = datetime.now()
    started_at = started_dt.isoformat(timespec="seconds")
    started = now()
    system = system_info()
    seen: dict[int, TurnTrace] = {}
    mic: MicSource | None = None
    sender: asyncio.Task | None = None
    records: list[TurnTrace] | None = None
    conversation = Conversation()
    companion = None
    user_id = default_user
    reason = EndReason.ERROR
    error: str | None = None
    try:
        first = json.loads(await asyncio.wait_for(ws.recv(), START_TIMEOUT))
        if first.get("type") != "start":
            raise ValueError(f"第一条消息应该是 start，实际是 {first!r}")
        user_id = str(first.get("user_id") or default_user)
        persona_id = str(first["persona"]) if first.get("persona") else None
        if services.cascade is not None:
            prompt_source, companion = open_prompt_source(services, user_id, persona_id)
        else:
            prompt_source, companion = None, None
        if companion is not None and not speaker_locked and companion.persona.voice.speaker:
            assert services.cascade is not None
            services.cascade.tts.set_speaker(companion.persona.voice.speaker)
        outbox: asyncio.Queue = asyncio.Queue()
        mic = MicSource()
        sink = NetSink(outbox, services.engine.sample_rate, out / "reply.wav")
        sender = asyncio.create_task(_send_loop(ws, outbox))
        to_page = page_events(outbox)

        def on_kind(kind: str, trace) -> None:
            if trace is not None:
                seen[trace.turn_id] = trace
            to_page(kind, trace)
            if on_event:
                on_event(kind, trace)

        def on_timing(msg: dict) -> None:
            turn = msg.get("turn")
            trace = seen.get(turn) if isinstance(turn, int) else None
            try:
                net, play = float(msg["net_first_recv"]), float(msg["play_begin"])
            except (KeyError, TypeError, ValueError):
                print(f"[埋点] 丢弃字段不全的 timing：{msg}", flush=True)
                return
            start = trace.events.get(TraceEvent.TURN_START) if trace is not None else None
            if trace is None or start is None or net < start or play < net:
                print(f"[埋点] 丢弃不在轮次时间轴上的 timing：{msg}", flush=True)
                return
            trace.events[TraceEvent.NET_FIRST_RECV] = net
            trace.events[TraceEvent.PLAY_BEGIN] = play
            trace.counts[TraceEvent.NET_FIRST_RECV] = 1
            trace.counts[TraceEvent.PLAY_BEGIN] = 1
            if isinstance(msg.get("rtt_ms"), (int, float)):
                trace.text["browser_rtt_ms"] = round(float(msg["rtt_ms"]), 1)

        rx = asyncio.create_task(_receive(ws, mic, outbox, on_timing))
        session = asyncio.create_task(run_session(mic, sink, services, config,
                                                  prompt_source=prompt_source,
                                                  conversation=conversation, on_event=on_kind))
        # 会话先结束是正常走完；接收先结束说明浏览器断线了，这时把会话也收掉
        await asyncio.wait({rx, session}, return_when=asyncio.FIRST_COMPLETED)
        rx.cancel()
        session.cancel()
        await asyncio.gather(rx, session, return_exceptions=True)
        if session.cancelled():
            raise BrowserGone
        records = session.result()                      # 会话自己出错的话，异常从这里抛出来
        reason = EndReason.COMPLETED

        outbox.put_nowait(("text", json.dumps({"type": "done"})))
        outbox.put_nowait((None, None))                 # 发送任务把 done 送出去之后退出
        await sender
        await ws.close(code=1000, reason="done")
        return records
    except asyncio.TimeoutError:
        reason = EndReason.START_TIMEOUT
        raise
    except BrowserGone:
        reason = EndReason.BROWSER_GONE
        raise
    except Exception as exc:
        if reason != EndReason.COMPLETED:
            reason = EndReason.ERROR
            error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if sender is not None:                          # 断线、出错：不让发送任务留在外面
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        if companion is not None:
            try:
                report = await companion.finish(conversation, SessionInfo(
                    session_id=out.name, user_id=user_id, started_at=started_dt,
                    ended_at=datetime.now(), turns=len(conversation.turns)))
                detail = f"，{report.memories} 条" if report.memories else ""
                failure = f"，{report.error}" if report.error else ""
                print(f"[记忆] {out.name} {report.status}{detail}，{report.ms:.0f}ms{failure}", flush=True)
            except Exception as exc:                     # noqa: BLE001 - 记忆整理失败不能吞掉轨迹
                print(f"[记忆] {out.name} 整理失败：{type(exc).__name__}: {exc}", flush=True)
        traces = records if records is not None else sorted(seen.values(), key=lambda t: t.turn_id)
        (out / "trace.jsonl").unlink(missing_ok=True)
        writer = TraceWriter(out / "trace.jsonl")
        for turn in traces:
            writer.write(turn)
        writer.close()
        if mic is not None and mic.heard:
            write_wav(out / "mic.wav", b"".join(mic.heard))   # 服务器实际收到的麦克风音频
        write_session_record(out, SessionRecord(
            session_id=out.name,
            started_at=started_at,
            ended_at=datetime.now().isoformat(timespec="seconds"),
            duration_sec=now() - started,
            end_reason=reason,
            turns=len(traces),
            config=config_snapshot or {},
            system=system,
            error=error,
            user_id=user_id if companion is not None else None,
            persona_id=companion.persona.id if companion is not None else None,
        ))


def _page(connection, request):
    """浏览器打开 http://地址/ 时返回网页；其它路径 404。WebSocket 握手（带 Upgrade 头）不归它管。"""
    if request.headers.get("Upgrade") is not None:
        return None                                    # WebSocket 握手，按默认流程走
    if request.path in ("/", "/index.html"):
        return Response(200, "OK", Headers({"Content-Type": "text/html; charset=utf-8",
                                            "Cache-Control": "no-cache"}), PAGE.read_bytes())
    return Response(404, "Not Found", Headers({"Content-Type": "text/plain; charset=utf-8"}), b"not found")


def start(host: str, port: int, services: Services, config: SessionConfig, *, out: str | Path = "runs",
          config_snapshot: dict | None = None, default_user: str = "local",
          speaker_locked: bool = False, on_event=None):
    """启动服务，返回一个 async with 可用的对象。端口传 0 表示随便挑一个空闲的。"""
    busy = asyncio.Lock()

    async def handler(ws) -> None:
        if busy.locked():
            await ws.send(json.dumps({"type": "busy"}))
            await ws.close(code=1013, reason="另一个浏览器正在对话")
            return
        async with busy:
            session_dir = Path(out) / "live" / time.strftime("%m%d-%H%M%S")
            try:
                records = await _one_session(ws, services, config, session_dir,
                                             config_snapshot=config_snapshot, default_user=default_user,
                                             speaker_locked=speaker_locked, on_event=on_event)
            except (BrowserGone, ConnectionClosed, asyncio.TimeoutError) as e:
                print(f"\n[浏览器断开] {session_dir}  {type(e).__name__}", flush=True)
                return
            print(f"\n会话结束：{session_dir}")
            for r in records:
                if "asr_text" in r.text:
                    line = f"第 {r.turn_id} 轮：识别 {r.text['asr_text']!r}"
                else:
                    line = f"第 {r.turn_id} 轮：语音输入"
                if r.text.get("interrupted"):
                    line += "  【被打断】"
                print(line)
            print(format_session_table([r.to_dict() for r in records]), flush=True)

    return serve(handler, host, port, process_request=_page, compression=None)


async def serve_forever(host: str, port: int, services: Services, config: SessionConfig, *,
                        out: str | Path = "runs", config_snapshot: dict | None = None,
                        default_user: str = "local", speaker_locked: bool = False,
                        on_event=None) -> None:
    async with start(host, port, services, config, out=out,
                     config_snapshot=config_snapshot, default_user=default_user,
                     speaker_locked=speaker_locked, on_event=on_event) as server:
        addr = server.sockets[0].getsockname()
        print(f"\n服务已启动。在自己电脑上建隧道：ssh -L {addr[1]}:127.0.0.1:{addr[1]} -p <端口> root@<主机>\n"
              f"然后打开 http://localhost:{addr[1]}/ ，点「开始对话」\n"
              f"输出目录：{Path(out) / 'live'}\n", flush=True)
        await server.serve_forever()

# ---------------------------------------------------------------- 全双工路线（3/4）

def duplex_page_events(outbox: asyncio.Queue):
    """把全双工会话的回调翻译成网页消息；不伪造 turn-based 状态日志。"""
    def send(msg: dict) -> None:
        outbox.put_nowait(("text", json.dumps(msg, ensure_ascii=False)))

    def on_event(kind: str, trace: TurnTrace | None) -> None:
        if kind == "speech_start":
            send({"type": "state", "event": kind, "from": "听", "to": "用户在说"})
        elif kind == "speech_stop":
            send({"type": "state", "event": kind, "from": "用户在说", "to": "思考中"})
        elif kind == "play_first":
            send({"type": "state", "event": kind, "from": "思考中", "to": "助手在说"})
        elif kind == "barge_in":
            send({"type": "state", "event": kind, "from": "助手在说", "to": "用户在说"})
            send({"type": "stop"})
            if trace is not None and trace.text.get("reply_raw"):
                send({"type": "reply", "text": trace.text["reply_raw"], "interrupted": True})
        elif kind == "play_done":
            if trace is not None and trace.text.get("reply_raw"):
                send({"type": "reply", "text": trace.text["reply_raw"], "interrupted": False})
            send({"type": "state", "event": kind, "from": "助手在说", "to": "听"})
        elif kind == "no_reply":
            send({"type": "state", "event": kind, "from": "思考中", "to": "听"})
    return on_event


async def _one_duplex_session(ws, services: DuplexServices, config: SessionConfig, out: Path, *,
                              config_snapshot: dict | None = None, on_event=None) -> list[TurnTrace]:
    out.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().isoformat(timespec="seconds")
    started = now()
    system = system_info()
    mic: MicSource | None = None
    sender: asyncio.Task | None = None
    records: list[TurnTrace] | None = None
    reason = EndReason.ERROR
    error: str | None = None
    try:
        first = json.loads(await asyncio.wait_for(ws.recv(), START_TIMEOUT))
        if first.get("type") != "start":
            raise ValueError(f"第一条消息应该是 start，实际是 {first!r}")
        outbox: asyncio.Queue = asyncio.Queue()
        mic = MicSource()
        sink = NetSink(outbox, services.engine.sample_rate, out / "reply.wav")
        sender = asyncio.create_task(_send_loop(ws, outbox))
        to_page = duplex_page_events(outbox)

        def on_kind(kind: str, trace) -> None:
            to_page(kind, trace)
            if on_event:
                on_event(kind, trace)

        rx = asyncio.create_task(_receive(ws, mic, outbox))
        session = asyncio.create_task(run_duplex_session(mic, sink, services, config, on_event=on_kind))
        await asyncio.wait({rx, session}, return_when=asyncio.FIRST_COMPLETED)
        rx.cancel()
        session.cancel()
        await asyncio.gather(rx, session, return_exceptions=True)
        if session.cancelled():
            raise BrowserGone
        records = session.result()
        reason = EndReason.COMPLETED
        outbox.put_nowait(("text", json.dumps({"type": "done"})))
        outbox.put_nowait((None, None))
        await sender
        await ws.close(code=1000, reason="done")
        return records
    except asyncio.TimeoutError:
        reason = EndReason.START_TIMEOUT
        raise
    except BrowserGone:
        reason = EndReason.BROWSER_GONE
        raise
    except Exception as exc:
        if reason != EndReason.COMPLETED:
            reason = EndReason.ERROR
            error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if sender is not None:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
        traces = records if records is not None else []
        (out / "trace.jsonl").unlink(missing_ok=True)
        writer = TraceWriter(out / "trace.jsonl")
        for turn in traces:
            writer.write(turn)
        writer.close()
        if mic is not None and mic.heard:
            write_wav(out / "mic.wav", b"".join(mic.heard))
        write_session_record(out, SessionRecord(
            session_id=out.name,
            started_at=started_at,
            ended_at=datetime.now().isoformat(timespec="seconds"),
            duration_sec=now() - started,
            end_reason=reason,
            turns=len(traces),
            config=config_snapshot or {},
            system=system,
            error=error,
        ))


def start_duplex(host: str, port: int, services: DuplexServices, config: SessionConfig, *,
                 out: str | Path = "runs", config_snapshot: dict | None = None, on_event=None):
    busy = asyncio.Lock()

    async def handler(ws) -> None:
        if busy.locked():
            await ws.send(json.dumps({"type": "busy"}))
            await ws.close(code=1013, reason="另一个浏览器正在对话")
            return
        async with busy:
            session_dir = Path(out) / "live" / time.strftime("%m%d-%H%M%S")
            try:
                records = await _one_duplex_session(
                    ws, services, config, session_dir,
                    config_snapshot=config_snapshot, on_event=on_event)
            except (BrowserGone, ConnectionClosed, asyncio.TimeoutError) as exc:
                print(f"\n[浏览器断开] {session_dir}  {type(exc).__name__}", flush=True)
                return
            print(f"\n会话结束：{session_dir}")
            for record in records:
                line = f"第 {record.turn_id} 轮：{record.text.get('reply_raw', '')!r}"
                if record.text.get("interrupted"):
                    line += "  【被打断】"
                print(line)
            print(format_session_table([r.to_dict() for r in records]), flush=True)

    return serve(handler, host, port, process_request=_page, compression=None)


async def serve_duplex_forever(host: str, port: int, services: DuplexServices, config: SessionConfig, *,
                               out: str | Path = "runs", config_snapshot: dict | None = None,
                               on_event=None) -> None:
    async with start_duplex(host, port, services, config, out=out,
                            config_snapshot=config_snapshot, on_event=on_event) as server:
        addr = server.sockets[0].getsockname()
        print(f"\n服务已启动。在自己电脑上建隧道：ssh -L {addr[1]}:127.0.0.1:{addr[1]} -p <端口> root@<主机>\n"
              f"然后打开 http://localhost:{addr[1]}/ ，点「开始对话」\n"
              f"输出目录：{Path(out) / 'live'}\n", flush=True)
        await server.serve_forever()
