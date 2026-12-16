import asyncio, json, os, sys, time, wave
from pathlib import Path

import numpy as np
import torch

MODELS = Path('/root/autodl-tmp/voice-agent-models')
MODEL_DIR = MODELS / 'tts-cosyvoice-300m-instruct'
OUT = Path(__file__).parent / 'out' / 'expressive_tts' / 'cosyvoice300m-instruct'
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path('/root/autodl-tmp/cosyvoice-src')
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / 'third_party' / 'Matcha-TTS'))

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

NEUTRAL = "You are a helpful assistant. 请用平静的语气说一句话。<|endofprompt|>"
HAPPY = "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>"
SAD = "You are a helpful assistant. 请非常伤心地说一句话。<|endofprompt|>"
ANGRY = "You are a helpful assistant. 请非常生气地说一句话。<|endofprompt|>"
SLOW = "You are a helpful assistant. 请用尽可能慢地语速说一句话。<|endofprompt|>"
FAST = "You are a helpful assistant. 请用尽可能快地语速说一句话。<|endofprompt|>"

EMO_TEXT = "今天天气不错，我们出去走走吧。"
CONTENT_TEXTS = [
    "你好，我是一个语音助手，很高兴认识你。",
    "好的，我已经帮你把会议改到明天下午三点半了。",
    "这个方案的风险主要在于成本，我建议先做一个两周的小范围试点。",
]
EMO_CASES = [
    ("neutral", NEUTRAL, EMO_TEXT),
    ("happy", HAPPY, EMO_TEXT),
    ("sad", SAD, EMO_TEXT),
    ("angry", ANGRY, EMO_TEXT),
    ("slow", SLOW, "别担心，慢慢来，我会一直陪着你。"),
    ("fast", FAST, "别担心，慢慢来，我会一直陪着你。"),
]

def save_wav(path, x, sr):
    x = np.clip(x, -1.0, 1.0)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())

def main():
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    cosy = AutoModel(model_dir=str(MODEL_DIR), fp16=True)
    load_s = time.perf_counter() - t0
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated() - before
    print(f"LOAD {load_s:.2f}s sr={cosy.sample_rate} alloc={alloc/1e9:.3f}GB device={torch.cuda.get_device_name(0)}", flush=True)
    print("SPKS", cosy.list_available_spks(), flush=True)

    def synth(text, instruct, stream):
        first = None; chunks = []; t = time.perf_counter()
        for out in cosy.inference_instruct(text, "中文女", instruct, stream=stream, text_frontend=False):
            if first is None:
                first = time.perf_counter() - t
            chunks.append(out["tts_speech"].cpu().float().numpy().reshape(-1))
        total = time.perf_counter() - t
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return first if first is not None else total, total, audio

    # warmup
    _, _, warm = synth("你好。", NEUTRAL, False)
    torch.cuda.synchronize()
    print(f"WARM audio={len(warm)/cosy.sample_rate:.2f}s alloc={torch.cuda.memory_allocated()/1e9:.3f}GB peak={torch.cuda.max_memory_allocated()/1e9:.3f}GB", flush=True)

    manifest = []
    for name, instruct, text in EMO_CASES:
        for stream in (False, True):
            first, total, audio = synth(text, instruct, stream)
            sec = len(audio) / cosy.sample_rate
            fn = f"emo_{name}_{'stream' if stream else 'full'}.wav"
            save_wav(OUT / fn, audio, cosy.sample_rate)
            row = dict(group='emotion', name=name, text=text, instruct=instruct, mode='stream' if stream else 'full',
                       file=fn, first_chunk_ms=round(first*1000), total_ms=round(total*1000),
                       audio_s=round(sec, 2), rtf=round(total/sec, 3) if sec else None)
            manifest.append(row)
            print('ROW', json.dumps(row, ensure_ascii=False), flush=True)

    for i, text in enumerate(CONTENT_TEXTS, 1):
        for stream in (False, True):
            first, total, audio = synth(text, "You are a helpful assistant.<|endofprompt|>", stream)
            sec = len(audio) / cosy.sample_rate
            fn = f"content_{i}_{'stream' if stream else 'full'}.wav"
            save_wav(OUT / fn, audio, cosy.sample_rate)
            row = dict(group='content', name=f's{i}', text=text, instruct="You are a helpful assistant.<|endofprompt|>",
                       mode='stream' if stream else 'full', file=fn, first_chunk_ms=round(first*1000),
                       total_ms=round(total*1000), audio_s=round(sec, 2), rtf=round(total/sec, 3) if sec else None)
            manifest.append(row)
            print('ROW', json.dumps(row, ensure_ascii=False), flush=True)

    torch.cuda.synchronize()
    print(f"PEAK alloc={torch.cuda.max_memory_allocated()/1e9:.3f}GB reserved={torch.cuda.max_memory_reserved()/1e9:.3f}GB", flush=True)
    (OUT / 'manifest_raw.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
