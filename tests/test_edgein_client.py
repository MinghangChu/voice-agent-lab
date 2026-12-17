"""EdgeIn /v1/realtime 协议翻译与 WebSocket 会话，用假连接回放事件，不启动服务。"""

import asyncio
import base64
import json

import pytest

from rawpipe.dialog.duplex import (
    AudioFrame,
    Decision,
    ResponseDone,
    ResponseStarted,
    SessionError,
    SpeechStarted,
    SpeechStopped,
    StopRequested,
    TranscriptDelta,
)
from rawpipe.services.edgein_client import EdgeInClientError, EdgeInRealtimeSession, EdgeInTranslator


def b64(pcm: bytes) -> str:
    return base64.b64encode(pcm).decode("ascii")


def test_translator_builds_client_messages_and_tracks_input_rate():
    translator = EdgeInTranslator(input_rate=16000, output_rate=24000)
    assert translator.session_update_message() == {
        "type": "session.update",
        "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}},
    }
    raw = b"\x01\x02\x03\x04"
    append = translator.append_message(raw)
    assert append["type"] == "input_audio_buffer.append"
    assert base64.b64decode(append["audio"]) == raw


def test_translator_maps_response_lifecycle_and_truncate():
    translator = EdgeInTranslator()
    created = {
        "type": "session.created",
        "session": {"audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 24000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        }},
    }
    assert translator.translate(created) == []
    assert translator.output_rate == 24000

    assert translator.translate({
        "type": "response.created", "turn": 1,
        "response": {"id": "resp_1", "status": "in_progress", "output": []},
    }) == [ResponseStarted(turn=1, response_id="resp_1")]
    assert translator.translate({
        "type": "response.output_item.added", "turn": 1, "response_id": "resp_1",
        "item": {"id": "item_1", "role": "assistant", "type": "message"},
    }) == []
    assert translator.translate({
        "type": "response.output_audio_transcript.delta", "turn": 1, "response_id": "resp_1",
        "item_id": "item_1", "delta": "你好", "text": "你好",
    }) == [TranscriptDelta(response_id="resp_1", text="你好", delta="你好")]

    pcm = b"\x01\x00" * 480
    events = translator.translate({
        "type": "response.output_audio.delta", "turn": 1, "response_id": "resp_1",
        "item_id": "item_1", "delta": b64(pcm), "rate": 24000, "sample_start": 0, "sample_end": 480,
    })
    assert events == [AudioFrame(
        response_id="resp_1", turn=1, item_id="item_1", pcm=pcm, rate=24000,
        sample_start=0, sample_end=480)]

    stop = {
        "type": "edgeinstant.playback.stop_requested", "turn": 1, "response_id": "resp_1",
        "played_samples": 480, "emitted_samples": 960, "reason": "yield",
    }
    assert translator.translate(stop) == [StopRequested(
        turn=1, response_id="resp_1", played_samples=480, emitted_samples=960, reason="yield")]
    assert translator.truncate_message("resp_1", played_samples=12000, output_rate=24000) == {
        "type": "conversation.item.truncate", "item_id": "item_1", "content_index": 0,
        "audio_end_ms": 500,
    }

    assert translator.translate({
        "type": "response.output_audio_transcript.done", "turn": 1, "response_id": "resp_1",
        "item_id": "item_1", "transcript": "你好", "played_samples": 960,
    }) == []
    done = translator.translate({
        "type": "response.done", "turn": 1,
        "response": {
            "id": "resp_1", "status": "cancelled",
            "output": [{"role": "assistant", "content": [{"type": "output_audio", "transcript": "你好"}]}],
            "status_details": {"type": "cancelled", "reason": "turn_detected", "edgeinstant_reason": "yield"},
        },
    })
    assert done == [ResponseDone(
        turn=1, response_id="resp_1", status="cancelled", transcript="你好",
        played_samples=960, reason="yield")]
    assert translator.truncate_message("resp_1", played_samples=480, output_rate=24000) is None


def test_translator_maps_speech_decision_error_and_completed_transcript():
    translator = EdgeInTranslator()
    assert translator.translate({
        "type": "input_audio_buffer.speech_started", "audio_start_ms": 320, "item_id": "u1",
    }) == [SpeechStarted(audio_start_ms=320, item_id="u1")]
    assert translator.translate({
        "type": "input_audio_buffer.speech_stopped", "audio_end_ms": 1280, "item_id": "u1",
    }) == [SpeechStopped(audio_end_ms=1280, item_id="u1")]
    assert translator.translate({
        "type": "edgeinstant.decision", "frame": 12, "playback": True,
        "action": "yield", "probabilities": [0.8, 0.1, 0.1],
    }) == [Decision(frame=12, playback=True, waiting=False, action="yield",
                    probabilities={"yield": 0.8, "continue": 0.1, "ignore": 0.1})]
    assert translator.translate({
        "type": "edgeinstant.decision", "frame": 13, "playback": False,
        "action": "ignore", "probabilities": [0.1, 0.2, 0.7],
    }) == [Decision(frame=13, playback=False, waiting=False, action="ignore",
                    probabilities={"answer": 0.1, "listen": 0.2, "ignore": 0.7})]
    assert translator.translate({
        "type": "error",
        "error": {"type": "invalid_request_error", "code": "bad_audio", "message": "oops"},
    }) == [SessionError(message="oops", code="bad_audio")]
    assert translator.translate({"type": "response.output_audio.done"}) == []
    assert translator.translate({
        "type": "response.created", "turn": 2, "response": {"id": "resp_2"}})
    done = translator.translate({
        "type": "response.done", "turn": 2,
        "response": {
            "id": "resp_2", "status": "completed",
            "output": [{"role": "assistant", "content": [{"type": "output_audio", "transcript": "好的。"}]}],
        },
    })
    assert done == [ResponseDone(
        turn=2, response_id="resp_2", status="completed", transcript="好的。",
        played_samples=None, reason=None)]


def test_translator_ignores_empty_or_unknown_audio_delta_and_rejects_bad_base64():
    translator = EdgeInTranslator()
    with pytest.raises(EdgeInClientError):
        translator.translate({
            "type": "response.output_audio.delta", "response_id": "r1",
            "delta": "***", "rate": 24000, "sample_start": 0, "sample_end": 0,
        })


class FakeWS:
    def __init__(self):
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.sent: list[str] = []
        self.closed = False

    def push(self, item) -> None:
        self.incoming.put_nowait(item)

    async def recv(self):
        return await self.incoming.get()

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def send(self, msg: str) -> None:
        self.sent.append(msg)

    async def close(self) -> None:
        self.closed = True
        self.push(None)


def test_realtime_session_handshakes_streams_events_and_sends_truncate():
    ws = FakeWS()
    ws.push(json.dumps({
        "type": "session.created",
        "session": {"audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 24000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        }},
    }))
    ws.push(json.dumps({"type": "session.updated"}))
    connected = []

    async def connect(url, **kwargs):
        connected.append((url, kwargs))
        return ws

    async def main():
        session = EdgeInRealtimeSession("ws://127.0.0.1:18611/v1/realtime", connect_fn=connect)
        await session.open()
        assert connected and connected[0][0].endswith("/v1/realtime")
        assert json.loads(ws.sent[0]) == {
            "type": "session.update",
            "session": {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}},
        }
        await session.feed(b"\x01\x02\x03\x04")
        assert json.loads(ws.sent[1])["type"] == "input_audio_buffer.append"

        ws.push(json.dumps({
            "type": "response.created", "turn": 1, "response": {"id": "resp_1"}}))
        ws.push(json.dumps({
            "type": "response.output_item.added", "turn": 1, "response_id": "resp_1",
            "item": {"id": "item_1", "role": "assistant"},
        }))
        ws.push(json.dumps({
            "type": "edgeinstant.playback.stop_requested", "turn": 1, "response_id": "resp_1",
            "played_samples": 480, "emitted_samples": 960, "reason": "yield",
        }))
        seen = []
        gen = session.events()
        while len(seen) < 2:
            seen.append(await asyncio.wait_for(anext(gen), 2))
        assert seen[0] == ResponseStarted(turn=1, response_id="resp_1")
        assert seen[1] == StopRequested(turn=1, response_id="resp_1", played_samples=480,
                                        emitted_samples=960, reason="yield")
        await session.confirm_playback(12000)
        truncate = json.loads(ws.sent[-1])
        assert truncate == {"type": "conversation.item.truncate", "item_id": "item_1",
                            "content_index": 0, "audio_end_ms": 500}
        await session.close()
        assert ws.closed

    asyncio.run(main())


def test_realtime_session_reports_connection_loss_as_session_error():
    ws = FakeWS()
    ws.push(json.dumps({
        "type": "session.created",
        "session": {"audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 24000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        }},
    }))
    ws.push(json.dumps({"type": "session.updated"}))

    async def connect(url, **kwargs):
        return ws

    async def main():
        session = EdgeInRealtimeSession("ws://127.0.0.1:1/v1/realtime", connect_fn=connect)
        await session.open()
        ws.push(None)
        event = await asyncio.wait_for(anext(session.events()), 2)
        assert isinstance(event, SessionError) and event.code == "connection_closed"
        await session.close()

    asyncio.run(main())
