"""临时 A/B 试听脚本：Kokoro-82M v1.0（当前默认） vs v1.1-zh（100 个中文音色）。

只用来生成试听 WAV 和合成耗时，不进正式链路。跑法：
    .venv/bin/python modules/tts/ab_kokoro_v11.py
输出：modules/tts/out/kokoro-v11/*.wav 和 manifest.json
"""

import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import rawpipe.services.tts as tts  # noqa: E402
from rawpipe.services.tts import KokoroTorchTTS  # noqa: E402

MODELS = Path("/root/autodl-tmp/voice-agent-models")
OUT = Path(__file__).parent / "out" / "kokoro-v11"
OUT.mkdir(parents=True, exist_ok=True)

TEXTS = [
    "你好，我是一个语音助手，很高兴认识你。",
    "今天是2026年12月8日，现在室外温度大约零下三度。",
    "好的，我已经帮你把会议改到明天下午三点半了。",
    "这个方案的风险主要在于成本，我建议先做一个两周的小范围试点。",
    "你可以直接说 OK，或者用 Python 写一个脚本。",
]

V11_VOICES = ["zf_001", "zf_003", "zf_005", "zf_007", "zf_017", "zf_028", "zm_010", "zm_025"]


class KokoroV11(KokoroTorchTTS):
    """v1.1-zh 的音色不在 KOKORO_ZH_SPEAKERS 表里，直接按文件名加载。"""

    def set_speaker(self, name: str) -> None:
        path = self._model_dir / "voices" / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        voice = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(voice, torch.Tensor):
            raise ValueError(f"音色文件格式不对：{path}")
        self._voice = voice
        self.speaker = name


def save_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)


def run_one(tag: str, synth, sample_rate: int, texts: list[str], manifest: list[dict]) -> None:
    for i, text in enumerate(texts, 1):
        t0 = time.perf_counter()
        pcm = synth(text)
        sec = time.perf_counter() - t0
        audio = len(pcm) / 2 / sample_rate
        name = f"{tag}_s{i}.wav"
        save_wav(OUT / name, pcm, sample_rate)
        manifest.append({"file": name, "voice": tag, "text": text,
                         "synth_ms": round(sec * 1000), "audio_s": round(audio, 2),
                         "rtf": round(sec / audio, 3) if audio else None})
        print(f"  {tag:14s} s{i} {len(text):2d}字 合成 {sec * 1000:5.0f}ms → {audio:4.1f}s")


torch.cuda.reset_peak_memory_stats()
print("加载 v1.0（zf_xiaoxiao）…", flush=True)
synth_backend = KokoroTorchTTS(MODELS / "tts-kokoro-82m-torch", speaker="zf_xiaoxiao",
                               device="cuda", lang="zh")
manifest: list[dict] = []
print("v1.0：", flush=True)
run_one("v10_zf_xiaoxiao", synth_backend.synth_sync, synth_backend.sample_rate, TEXTS, manifest)

print("加载 v1.1-zh（8 个音色）…", flush=True)
tts.KOKORO_TORCH_MODEL = "kokoro-v1_1-zh.pth"          # 让父类去找 v1.1 权重
tts.KOKORO_TORCH_REPO = "hexgrad/Kokoro-82M-v1.1-zh"  # 关键：ZHG2P 按 repo 名选 1.1 版分词
v11 = KokoroV11(MODELS / "tts-kokoro-v1_1-zh", speaker="zf_001", device="cuda", lang="zh")

# 官方 make_zh.py 的做法：中英混排时用英语 G2P 把英文词转成音素，否则 ZHG2P 会把英文删掉
from kokoro import KPipeline  # noqa: E402

_en_pipeline = KPipeline(lang_code="a", repo_id=tts.KOKORO_TORCH_REPO, model=False)


def _en_callable(text: str) -> str:
    return next(_en_pipeline(text)).phonemes


v11._pipeline = KPipeline(lang_code="z", repo_id=tts.KOKORO_TORCH_REPO,
                          model=v11._model, en_callable=_en_callable)
for voice in V11_VOICES:
    v11.set_speaker(voice)
    print(f"v1.1 {voice}：", flush=True)
    run_one(f"v11_{voice}", v11.synth_sync, v11.sample_rate, TEXTS, manifest)

(OUT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"\n峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")
print(f"试听文件：{OUT}")
