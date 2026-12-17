"""EdgeIn /v1/realtime WebSocket 客户端与协议翻译。

EdgeIn 事件与 DuplexEvent 的翻译放在 EdgeInTranslator 里，不依赖网络，方便单测；
EdgeInRealtimeSession 负责握手、持续发送 16k PCM 和把服务端事件送进队列。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from typing import Any, AsyncIterator

from ..dialog.duplex import (
    AudioFrame,
    Decision,
    DuplexEvent,
    ResponseDone,
    ResponseStarted,
    SessionError,
    SpeechStarted,
    SpeechStopped,
    StopRequested,
    TranscriptDelta,
)

_END = object()


class EdgeInClientError(RuntimeError):
    """EdgeIn 连接、握手或协议消息不符合预期。"""


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class EdgeInTranslator:
    """把 EdgeIn Realtime 事件翻译成 lab 的 DuplexEvent；同时保存 item_id 供停播截断使用。"""

    def __init__(self, input_rate: int = 16000, output_rate: int = 24000):
        self.input_rate = input_rate
        self.output_rate = output_rate
        self._item_by_response: dict[str, str] = {}
        self._transcript: dict[str, str] = {}
        self._played_samples: dict[str, int] = {}
        self._turn_by_response: dict[str, int] = {}
        self._last_response_id: str | None = None

    def session_update_message(self) -> dict[str, Any]:
        return {
            "type": "session.update",
            "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": self.input_rate}}}},
        }

    def append_message(self, frame: bytes) -> dict[str, Any]:
        return {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(frame).decode("ascii"),
        }

    def truncate_message(self, response_id: str, played_samples: int,
                         output_rate: int | None = None) -> dict[str, Any] | None:
        item_id = self._item_by_response.get(response_id)
        if item_id is None:
            return None
        rate = output_rate or self.output_rate
        return {
            "type": "conversation.item.truncate",
            "item_id": item_id,
            "content_index": 0,
            "audio_end_ms": played_samples * 1000 // rate,
        }

    def translate(self, event: dict[str, Any]) -> list[DuplexEvent]:
        kind = event.get("type")
        if kind == "session.created":
            session = event.get("session") or {}
            rate = (((session.get("audio") or {}).get("output") or {}).get("format") or {}).get("rate")
            if isinstance(rate, int):
                self.output_rate = rate
            return []
        if kind == "input_audio_buffer.speech_started":
            return [SpeechStarted(audio_start_ms=_optional_int(event.get("audio_start_ms")),
                                  item_id=event.get("item_id"))]
        if kind == "input_audio_buffer.speech_stopped":
            return [SpeechStopped(audio_end_ms=_optional_int(event.get("audio_end_ms")),
                                  item_id=event.get("item_id"))]
        if kind == "edgeinstant.decision":
            playback = bool(event.get("playback", False))
            probabilities = event.get("probabilities")
            if isinstance(probabilities, dict):
                mapped = dict(probabilities)
            elif isinstance(probabilities, (list, tuple)):
                labels = ("yield", "continue", "ignore") if playback else ("answer", "listen", "ignore")
                mapped = {name: float(value) for name, value in zip(labels, probabilities)}
            else:
                mapped = {}
            return [Decision(
                frame=int(event.get("frame") or 0),
                playback=playback,
                waiting=bool(event.get("waiting", False)),
                action=event.get("action"),
                probabilities=mapped,
            )]
        if kind == "response.created":
            response = event.get("response") or {}
            response_id = response.get("id") or event.get("response_id")
            if not response_id:
                raise EdgeInClientError("response.created 缺少 response.id")
            turn = int(event.get("turn") or 0)
            self._last_response_id = response_id
            self._turn_by_response[response_id] = turn
            self._transcript.setdefault(response_id, "")
            return [ResponseStarted(turn=turn, response_id=response_id)]
        if kind == "response.output_item.added":
            response_id = event.get("response_id") or self._last_response_id
            item = event.get("item") or {}
            if response_id and item.get("role") == "assistant" and item.get("id"):
                self._item_by_response[response_id] = str(item["id"])
            return []
        if kind == "response.output_audio_transcript.delta":
            response_id = event.get("response_id") or self._last_response_id or ""
            delta = str(event.get("delta") or "")
            text = event.get("text")
            if not isinstance(text, str):
                text = self._transcript.get(response_id, "") + delta
            self._transcript[response_id] = text
            return [TranscriptDelta(response_id=response_id, text=text, delta=delta)]
        if kind == "response.output_audio.delta":
            response_id = event.get("response_id") or self._last_response_id or ""
            raw_delta = str(event.get("delta") or "")
            try:
                pcm = base64.b64decode(raw_delta, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise EdgeInClientError(f"response.output_audio.delta 的 base64 不合法：{exc}") from exc
            item_id = event.get("item_id")
            if response_id and item_id:
                self._item_by_response[response_id] = str(item_id)
            rate = int(event.get("rate") or self.output_rate)
            sample_start = int(event.get("sample_start") or 0)
            sample_end = int(event.get("sample_end") or (sample_start + len(pcm) // 2))
            audio_turn = event.get("turn")
            if audio_turn is None:
                audio_turn = self._turn_by_response.get(response_id)
            return [AudioFrame(
                response_id=response_id, pcm=pcm, rate=rate,
                sample_start=sample_start, sample_end=sample_end,
                turn=int(audio_turn) if audio_turn is not None else None,
                item_id=str(item_id) if item_id else self._item_by_response.get(response_id),
            )]
        if kind == "response.output_audio_transcript.done":
            response_id = event.get("response_id") or self._last_response_id or ""
            transcript = event.get("transcript")
            if isinstance(transcript, str):
                self._transcript[response_id] = transcript
            played = _optional_int(event.get("played_samples"))
            if played is not None:
                self._played_samples[response_id] = played
            return []
        if kind == "response.done":
            response = event.get("response") or {}
            response_id = response.get("id") or event.get("response_id") or self._last_response_id or ""
            status = str(response.get("status") or event.get("status") or "completed")
            transcript = ""
            for item in response.get("output") or []:
                if not isinstance(item, dict):
                    continue
                for part in item.get("content") or []:
                    if isinstance(part, dict) and isinstance(part.get("transcript"), str):
                        transcript = part["transcript"]
                        break
                if transcript:
                    break
            if not transcript:
                transcript = self._transcript.get(response_id, "")
            reason = None
            details = response.get("status_details")
            if isinstance(details, dict):
                reason = details.get("edgeinstant_reason") or details.get("reason")
                error = details.get("error")
                if reason is None and isinstance(error, dict):
                    reason = error.get("code") or error.get("message")
            done_turn = event.get("turn")
            if done_turn is None:
                done_turn = self._turn_by_response.get(response_id, 0)
            played = self._played_samples.pop(response_id, None)
            self._item_by_response.pop(response_id, None)
            self._transcript.pop(response_id, None)
            self._turn_by_response.pop(response_id, None)
            return [ResponseDone(
                turn=int(done_turn), response_id=response_id, status=status,
                transcript=transcript, played_samples=played,
                reason=str(reason) if reason is not None else None,
            )]
        if kind == "edgeinstant.playback.stop_requested":
            response_id = event.get("response_id") or self._last_response_id
            return [StopRequested(
                turn=int(event.get("turn") or 0),
                response_id=str(response_id) if response_id else None,
                played_samples=_optional_int(event.get("played_samples")),
                emitted_samples=_optional_int(event.get("emitted_samples")),
                reason=str(event.get("reason") or ""),
            )]
        if kind == "error":
            error = event.get("error") or {}
            if isinstance(error, dict):
                message = str(error.get("message") or "EdgeIn error")
                code = error.get("code") or error.get("type")
            else:
                message, code = str(error), None
            return [SessionError(message=message, code=str(code) if code else None)]
        return []


def _decode_message(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise EdgeInClientError(f"EdgeIn 发来非 JSON 消息：{raw!r}") from exc
    if not isinstance(value, dict):
        raise EdgeInClientError(f"EdgeIn 消息不是 JSON 对象：{value!r}")
    return value


class EdgeInRealtimeSession:
    """一条 /v1/realtime WebSocket 会话，实现 DuplexSession。"""

    def __init__(self, url: str, *, input_rate: int = 16000, output_rate: int = 24000,
                 connect_fn=None, handshake_timeout: float = 30.0):
        self.url = url
        self._connect_fn = connect_fn
        self.handshake_timeout = handshake_timeout
        self._translator = EdgeInTranslator(input_rate=input_rate, output_rate=output_rate)
        self._expected_output_rate = output_rate
        self._ws: Any = None
        self._reader: asyncio.Task | None = None
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._pending_truncate: str | None = None
        self._closed = False
        self._closing = False

    @property
    def output_rate(self) -> int:
        return self._translator.output_rate

    async def open(self) -> None:
        connect = self._connect_fn
        if connect is None:
            from websockets.asyncio.client import connect as _connect

            connect = _connect
        self._ws = await connect(self.url, max_size=None)
        try:
            first = _decode_message(await asyncio.wait_for(self._ws.recv(), self.handshake_timeout))
            if first.get("type") != "session.created":
                raise EdgeInClientError(f"第一条消息应为 session.created，实际是 {first.get('type')!r}")
            self._translator.translate(first)
            if self.output_rate != self._expected_output_rate:
                raise EdgeInClientError(
                    f"EdgeIn 输出采样率 {self.output_rate} 与配置 {self._expected_output_rate} 不一致")
            await self._ws.send(json.dumps(self._translator.session_update_message(), ensure_ascii=False))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.handshake_timeout
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise EdgeInClientError("等待 session.updated 超时")
                message = _decode_message(await asyncio.wait_for(self._ws.recv(), remaining))
                kind = message.get("type")
                if kind == "session.updated":
                    break
                if kind == "error":
                    error = message.get("error") or {}
                    raise EdgeInClientError(f"session.update 失败：{error}")
        except Exception:
            await self.close()
            raise
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                message = _decode_message(raw)
                for event in self._translator.translate(message):
                    if isinstance(event, StopRequested):
                        self._pending_truncate = event.response_id
                    self._inbox.put_nowait(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 交给会话运行循环作为错误事件抛出
            if not self._closing:
                self._inbox.put_nowait(SessionError(
                    message=f"EdgeIn WebSocket 错误：{type(exc).__name__}: {exc}",
                    code="connection_closed"))
        else:
            if not self._closing:
                self._inbox.put_nowait(SessionError(message="EdgeIn 服务端关闭了连接", code="connection_closed"))
        finally:
            self._inbox.put_nowait(_END)

    async def feed(self, frame: bytes) -> None:
        if self._ws is None:
            raise EdgeInClientError("EdgeIn 会话尚未打开")
        await self._ws.send(json.dumps(self._translator.append_message(frame), ensure_ascii=False))

    async def events(self) -> AsyncIterator[DuplexEvent]:
        while True:
            item = await self._inbox.get()
            if item is _END:
                return
            yield item

    async def confirm_playback(self, played_samples: int) -> None:
        response_id = self._pending_truncate
        self._pending_truncate = None
        if response_id is None or self._ws is None:
            return
        message = self._translator.truncate_message(response_id, played_samples, self.output_rate)
        if message is not None:
            await self._ws.send(json.dumps(message, ensure_ascii=False))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._closing = True
        ws, self._ws = self._ws, None
        reader, self._reader = self._reader, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001 - 关闭时连接可能已经断开
                pass
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        self._inbox.put_nowait(_END)
