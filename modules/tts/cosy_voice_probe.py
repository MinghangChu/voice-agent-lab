"""CosyVoice3-0.5B 试听/延迟探针（实验脚本，不进正式链路）。

运行：
    PYTHONPATH=/root/cosy-env:/root/autodl-tmp/cosyvoice-src:/root/autodl-tmp/cosyvoice-src/third_party/Matcha-TTS \
    .venv/bin/python modules/tts/cosy_voice_probe.py

- 源码：FunAudioLLM/CosyVoice@main 与 shivammehta25/Matcha-TTS@main（codeload.github.com 官方 tarball，
  sha256 分别 abb2a624…b3118208、a596df64…928513775；与 ghfast.top 副本逐字节一致），已解压到
  /root/autodl-tmp/cosyvoice-src
- 依赖：/root/cosy-env（--target 安装，torch 复用项目 .venv 的 2.7.1+cu126）
- 权重：/root/autodl-tmp/voice-agent-models/tts-cosyvoice3-0.5b（ModelScope，5.4GB，保留用于构造测试集）
- 完整说明：docs/CosyVoice3-0.5B-本地试跑.md
输出：modules/tts/out/cosyvoice3/*.wav + manifest.json
"""

import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

MODELS = Path("/root/autodl-tmp/voice-agent-models")
MODEL_DIR = MODELS / "tts-cosyvoice3-0.5b"
SRC = Path(os.environ.get("COSY_SRC", "/root/autodl-tmp/cosyvoice-src"))
OUT = Path(__file__).parent / "out" / "cosyvoice3"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "third_party" / "Matcha-TTS"))

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
PROMPT_WAV = str(SRC / "asset" / "zero_shot_prompt.wav")

TEXTS = [
    "你好，我是一个语音助手，很高兴认识你。",
    "今天是2026年12月8日，现在室外温度大约零下三度。",
    "好的，我已经帮你把会议改到明天下午三点半了。",
    "这个方案的风险主要在于成本，我建议先做一个两周的小范围试点。",
    "你可以直接说 OK，或者用 Python 写一个脚本。",
    "Sure. I can also switch to English if you prefer.",
]


def save_wav(path: Path, x: np.ndarray, sample_rate: int) -> None:
    x = np.clip(x, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def main() -> None:
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cosy = AutoModel(model_dir=str(MODEL_DIR), fp16=True)
    print(f"加载 {time.perf_counter() - t0:.1f}s，采样率 {cosy.sample_rate}Hz")

    # 先把 prompt 音色缓存成 spk id，后面每句不再重复编码
    cosy.add_zero_shot_spk(PROMPT_TEXT, PROMPT_WAV, "default")

    def synth(text: str, stream: bool):
        first = None
        chunks = []
        t = time.perf_counter()
        for out in cosy.inference_zero_shot(text, "", "", zero_shot_spk_id="default",
                                            stream=stream, text_frontend=False):
            if first is None:
                first = time.perf_counter() - t
            chunks.append(out["tts_speech"].cpu().numpy().reshape(-1))
        total = time.perf_counter() - t
        return first, total, np.concatenate(chunks)

    # 预热
    synth("你好。", stream=False)
    torch.cuda.synchronize()
    print(f"预热后显存 {torch.cuda.memory_allocated() / 1e9:.2f}GB")

    manifest = []
    for stream in (False, True):
        tag = "stream" if stream else "full"
        for i, text in enumerate(TEXTS, 1):
            first, total, audio = synth(text, stream)
            name = f"cosy3_{tag}_s{i}.wav"
            save_wav(OUT / name, audio, cosy.sample_rate)
            sec = len(audio) / cosy.sample_rate
            manifest.append({"file": name, "mode": tag, "text": text,
                             "first_chunk_ms": round(first * 1000),
                             "total_ms": round(total * 1000),
                             "audio_s": round(sec, 2),
                             "rtf": round(total / sec, 3) if sec else None})
            print(f"  {tag:6s} s{i} {len(text):2d}字 首块 {first * 1000:5.0f}ms "
                  f"总 {total * 1000:5.0f}ms → {sec:4.1f}s（RTF {total / sec:.2f}）")

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
    print(f"试听文件：{OUT}")


if __name__ == "__main__":
    main()
