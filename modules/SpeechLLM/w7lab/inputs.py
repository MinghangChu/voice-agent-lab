"""W7 演示用的中文客服对话输入：本地 TTS 合成用户轮次并写 dialogue 脚本。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

DIALOGUE_ZH = (
    "你好，我上周买的东西到现在还没收到，能帮我查一下吗？",
    "订单号是 A B C 1 2 3。",
    "那大概什么时候能送到？",
    "如果明天还不到，可以退款吗？",
    "好的，谢谢你。",
)

DEFAULT_TTS_MODEL_DIR = (
    "/root/autodl-tmp/voice-agent-models/tts-kokoro-v1_1-zh"
)

Synth = Callable[[str], tuple[np.ndarray, int]]


def write_dialogue_script(
    texts: tuple[str, ...] | list[str],
    audio_paths: list[Path],
    script_path: Path,
) -> Path:
    if len(texts) != len(audio_paths):
        raise ValueError("texts and audio_paths must have the same length")
    if not texts:
        raise ValueError("at least one turn is required")
    script_path = Path(script_path)
    script_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "turns": [
            {"audio": str(Path(path).resolve()), "text": text}
            for text, path in zip(texts, audio_paths)
        ]
    }
    script_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return script_path


def make_dialogue_inputs(
    output_dir: Path,
    *,
    texts: tuple[str, ...] = DIALOGUE_ZH,
    tts_model_dir: Path = Path(DEFAULT_TTS_MODEL_DIR),
    speaker: str = "zf_001",
    synth: Synth | None = None,
) -> tuple[list[Path], Path]:
    """合成用户语音到 output_dir，并在其父目录写 dialogue_zh.json。"""

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if synth is None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from rawpipe.services.tts import KokoroTorchTTS

        tts = KokoroTorchTTS(
            Path(tts_model_dir), speaker=speaker, device="cuda"
        )

        def synth(text: str) -> tuple[np.ndarray, int]:
            pcm = tts.synth_sync(text)
            return np.frombuffer(pcm, dtype=np.int16), tts.sample_rate

    audio_paths: list[Path] = []
    for index, text in enumerate(texts, start=1):
        samples, sample_rate = synth(text)
        path = output_dir / f"user_{index:02d}.wav"
        sf.write(path, np.asarray(samples, dtype=np.int16), sample_rate)
        audio_paths.append(path)
    script_path = write_dialogue_script(
        texts, audio_paths, output_dir.parent / "dialogue_zh.json"
    )
    return audio_paths, script_path
