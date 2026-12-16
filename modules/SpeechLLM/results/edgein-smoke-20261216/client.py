"""Stream a WAV to an EdgeIn realtime server and record latency/events."""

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


async def stream_mic(ws, pcm, frame, rate, send_silence_sec, done_event):
    loop = asyncio.get_running_loop()
    start = loop.time()
    offset = 0
    total = len(pcm)
    # send at wall-clock speed
    while offset < total:
        target = start + offset / rate
        await asyncio.sleep(max(0.0, target - loop.time()))
        chunk = pcm[offset:offset + frame].tobytes().ljust(frame * 2, b"\0")
        await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        offset += frame
    t_audio_end = loop.time()
    silence_end = t_audio_end + send_silence_sec
    while loop.time() < silence_end and not done_event.is_set():
        chunk = (b"\0" * (frame * 2))
        await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        await asyncio.sleep(frame / rate)
    return t_audio_end


async def run(args):
    samples, rate = sf.read(args.wav, dtype="float32", always_2d=True)
    events = []
    record = {"wav": str(args.wav), "input_sec": len(samples) / rate}
    async with aiohttp.ClientSession(args.url, timeout=aiohttp.ClientTimeout(total=None)) as client:
        async with client.ws_connect("/v1/realtime", max_msg_size=0) as ws:
            ready = await ws.receive_json(timeout=30)
            if ready["type"] != "session.created":
                raise RuntimeError(ready)
            session = ready["session"]
            input_rate = session["audio"]["input"]["format"]["rate"]
            output_rate = session["audio"]["output"]["format"]["rate"]
            mono = resample_poly(samples.mean(axis=1), input_rate, rate) if input_rate != rate else samples.mean(axis=1)
            pcm = np.clip(mono * 32768, -32768, 32767).astype("<i2")
            frame = input_rate // 50  # 20 ms
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            input_end_t = t0 + len(mono) / input_rate
            record["input_end_t"] = round(len(mono) / input_rate, 3)
            record["input_rate"] = input_rate
            record["output_rate"] = output_rate

            done = asyncio.Event()
            sender = asyncio.create_task(stream_mic(ws, pcm, frame, input_rate, args.silence, done))

            audio = bytearray()
            transcript_parts = []
            first_audio = None
            t_audio_end = None
            final = None
            timeout_at = t0 + len(samples) / rate + args.timeout
            try:
                while loop.time() < timeout_at:
                    timeout = max(0.1, min(1.0, timeout_at - loop.time()))
                    try:
                        event = await ws.receive_json(timeout=timeout)
                    except asyncio.TimeoutError:
                        if sender.done():
                            t_audio_end = t_audio_end or loop.time()
                            if final is not None:
                                break
                        continue
                    now = loop.time()
                    kind = event.get("type")
                    rec = {"t": round(now - t0, 3), "type": kind}
                    if kind == "response.output_audio.delta":
                        if first_audio is None:
                            first_audio = now
                            rec["first_audio_after_audio_end"] = None
                        audio.extend(base64.b64decode(event["delta"]))
                        rec["bytes"] = len(base64.b64decode(event["delta"]))
                    elif kind == "response.output_audio_transcript.delta":
                        transcript_parts.append(event.get("delta", ""))
                    elif kind == "response.output_audio_transcript.done":
                        rec["transcript"] = event.get("transcript", "")
                    elif kind == "input_audio_buffer.speech_started":
                        rec["item_id"] = event.get("item_id")
                    elif kind in ("response.done", "error", "edgeinstant.playback.stop_requested"):
                        rec["detail"] = {k: v for k, v in event.items() if k not in ("response",)}
                        if kind == "response.done":
                            final = event
                            done.set()
                    if kind not in ("response.output_audio.delta", "edgeinstant.decision", "edgeinstant.backchannel"):
                        events.append(rec)
                    elif len(events) == 0 or events[-1]["type"] != kind:
                        events.append(rec)
                    if kind == "response.done":
                        break
                if not sender.done():
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender
                else:
                    t_audio_end = t_audio_end or loop.time()
            finally:
                if not sender.done():
                    sender.cancel()
                    with suppress(asyncio.CancelledError):
                        await sender
            record["t_audio_end"] = round(t_audio_end - t0, 3) if t_audio_end else None
            record["first_audio_t"] = round(first_audio - t0, 3) if first_audio else None
            record["first_audio_after_input_end_ms"] = round((first_audio - input_end_t) * 1000, 1) if first_audio else None
            record["audio_bytes"] = len(audio)
            record["audio_sec"] = round(len(audio) / (2 * output_rate), 3)
            if final is not None:
                record["response_status"] = final["response"].get("status")
                out = final["response"].get("output") or []
                if out:
                    content = out[0].get("content") or []
                    if content:
                        record["transcript"] = content[0].get("transcript")
                        record["text"] = "".join(transcript_parts)
            record["events"] = events[-40:]
            if args.out and audio:
                with wave.open(args.out, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(output_rate)
                    w.writeframes(bytes(audio))
                record["out"] = args.out
            print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wav")
    p.add_argument("--url", default="http://127.0.0.1:18611")
    p.add_argument("--out", default="/tmp/edgein_smoke/reply.wav")
    p.add_argument("--silence", type=float, default=8.0)
    p.add_argument("--timeout", type=float, default=90.0)
    args = p.parse_args()
    asyncio.run(run(args))
