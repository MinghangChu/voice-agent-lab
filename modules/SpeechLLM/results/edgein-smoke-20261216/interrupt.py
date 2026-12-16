"""Stream q1, wait for the reply to start, interrupt with q3, and record events."""

import argparse
import asyncio
import base64
import json
import time
import wave
from contextlib import suppress

import aiohttp
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_pcm(path, rate):
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if sr != rate:
        mono = resample_poly(mono, rate, sr)
    return np.clip(mono * 32768, -32768, 32767).astype("<i2")


async def send_audio(ws, pcm, frame, rate):
    for i in range(0, len(pcm), frame):
        chunk = pcm[i:i + frame].tobytes().ljust(frame * 2, b"\0")
        await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        await asyncio.sleep(frame / rate)


async def send_silence(ws, frame, rate, seconds):
    chunk = base64.b64encode(b"\0" * (frame * 2)).decode()
    for _ in range(int(seconds * rate / frame)):
        await ws.send_json({"type": "input_audio_buffer.append", "audio": chunk})
        await asyncio.sleep(frame / rate)


async def run(args):
    async with aiohttp.ClientSession(args.url, timeout=aiohttp.ClientTimeout(total=None)) as client:
        async with client.ws_connect("/v1/realtime", max_msg_size=0) as ws:
            ready = await ws.receive_json(timeout=30)
            if ready["type"] != "session.created":
                raise RuntimeError(ready)
            session = ready["session"]
            input_rate = session["audio"]["input"]["format"]["rate"]
            output_rate = session["audio"]["output"]["format"]["rate"]
            q1 = load_pcm(args.first, input_rate)
            q2 = load_pcm(args.interrupt, input_rate)
            frame = input_rate // 50
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            first_audio = asyncio.Event()
            stop_audio = asyncio.Event()
            state = {
                "interrupt_start": None,
                "speech_started_after_interrupt": None,
                "stop_requested": None,
                "first_audio": None,
                "responses": [],
                "events": [],
                "audio": [bytearray(), bytearray()],
                "transcripts": ["", ""],
                "item_id": None,
                "response_index": 0,
                "audio_received_sec": 0.0,
            }

            async def writer():
                await send_audio(ws, q1, frame, input_rate)
                silence = base64.b64encode(b"\0" * (frame * 2)).decode()
                deadline = loop.time() + 30
                while not first_audio.is_set() and loop.time() < deadline:
                    await ws.send_json({"type": "input_audio_buffer.append", "audio": silence})
                    await asyncio.sleep(frame / input_rate)
                if not first_audio.is_set():
                    return
                state["interrupt_start"] = loop.time()
                await send_audio(ws, q2, frame, input_rate)
                await send_silence(ws, frame, input_rate, args.silence)

            sender = asyncio.create_task(writer())
            timeout_at = loop.time() + args.timeout
            try:
                while loop.time() < timeout_at:
                    try:
                        event = await ws.receive_json(timeout=1.0)
                    except asyncio.TimeoutError:
                        if len(state["responses"]) >= 2:
                            break
                        continue
                    now = loop.time()
                    kind = event.get("type")
                    rec = {"t": round(now - t0, 3), "type": kind}
                    if kind == "response.output_audio.delta":
                        if state["first_audio"] is None:
                            state["first_audio"] = now
                            first_audio.set()
                        raw = base64.b64decode(event["delta"])
                        idx = state["response_index"]
                        if idx < 2:
                            state["audio"][idx].extend(raw)
                            state["audio_received_sec"] += len(raw) / (2 * output_rate)
                        rec["bytes"] = len(raw)
                    elif kind == "response.output_audio_transcript.delta":
                        idx = state["response_index"]
                        if idx < 2:
                            state["transcripts"][idx] += event.get("delta", "")
                    elif kind == "input_audio_buffer.speech_started":
                        if state["interrupt_start"] is not None and state["speech_started_after_interrupt"] is None:
                            state["speech_started_after_interrupt"] = now
                        rec["item_id"] = event.get("item_id")
                    elif kind == "edgeinstant.playback.stop_requested":
                        if state["stop_requested"] is None:
                            state["stop_requested"] = now
                        rec["turn"] = event.get("turn")
                        item_id = state["item_id"]
                        if item_id:
                            played_ms = int(state["audio_received_sec"] * 1000)
                            rec["truncate_ms"] = played_ms
                            await ws.send_json({
                                "type": "conversation.item.truncate",
                                "item_id": item_id,
                                "content_index": 0,
                                "audio_end_ms": played_ms,
                            })
                        stop_audio.set()
                    elif kind == "response.output_item.added":
                        item = event.get("item") or {}
                        if item.get("role") == "assistant" and item.get("id"):
                            state["item_id"] = item["id"]
                        rec["item_id"] = item.get("id")
                    elif kind == "response.done":
                        status = (event.get("response") or {}).get("status")
                        rec["status"] = status
                        state["responses"].append({"t": round(now - t0, 3), "status": status})
                        state["response_index"] += 1
                        state["audio_received_sec"] = 0.0
                        if state["response_index"] >= 2:
                            break
                    elif kind == "error":
                        rec["error"] = event
                    if kind not in ("response.output_audio.delta", "edgeinstant.decision", "edgeinstant.backchannel"):
                        state["events"].append(rec)
                    elif not state["events"] or state["events"][-1]["type"] != kind:
                        state["events"].append(rec)
            finally:
                if not sender.done():
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender

            result = {
                "first_audio_t": round(state["first_audio"] - t0, 3) if state["first_audio"] else None,
                "interrupt_start_t": round(state["interrupt_start"] - t0, 3) if state["interrupt_start"] else None,
                "speech_started_ms_after_interrupt": round((state["speech_started_after_interrupt"] - state["interrupt_start"]) * 1000, 1)
                if state["speech_started_after_interrupt"] and state["interrupt_start"] else None,
                "stop_requested_ms_after_interrupt": round((state["stop_requested"] - state["interrupt_start"]) * 1000, 1)
                if state["stop_requested"] and state["interrupt_start"] else None,
                "responses": state["responses"],
                "transcripts": state["transcripts"],
                "audio_sec": [round(len(a) / (2 * output_rate), 3) for a in state["audio"]],
                "events": state["events"][:80],
            }
            for i, a in enumerate(state["audio"]):
                if a:
                    path = args.out_prefix + f"_{i}.wav"
                    with wave.open(path, "wb") as w:
                        w.setnchannels(1); w.setsampwidth(2); w.setframerate(output_rate)
                        w.writeframes(bytes(a))
                    result[f"out_{i}"] = path
            print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--first", default="/root/projects/voice-agent-lab/data/questions/q1.wav")
    p.add_argument("--interrupt", default="/root/projects/voice-agent-lab/data/questions/q3.wav")
    p.add_argument("--url", default="http://127.0.0.1:18611")
    p.add_argument("--out-prefix", default="/tmp/edgein_smoke/int")
    p.add_argument("--silence", type=float, default=8.0)
    p.add_argument("--timeout", type=float, default=90.0)
    args = p.parse_args()
    asyncio.run(run(args))
