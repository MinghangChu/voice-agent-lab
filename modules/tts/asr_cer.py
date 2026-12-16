"""用项目自带的 SenseVoice 转写 A/B 生成的 WAV，算字错误率（CER），作为音质的客观代理。

    .venv/bin/python modules/tts/asr_cer.py modules/tts/out/kokoro-v11
"""

import json
import re
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rawpipe.audio.format import float_to_pcm, resample  # noqa: E402
from rawpipe.services.stt import SherpaOfflineSTT  # noqa: E402

MODELS = Path("/root/autodl-tmp/voice-agent-models")
DROP = re.compile(r"[，。！？、,.!?；;：:\s\"'“”‘’（）()【】\[\]—…~`*#|\\<>-]")


def norm(s: str) -> str:
    return DROP.sub("", s.lower())


def cer(ref: str, hyp: str) -> float:
    ref, hyp = norm(ref), norm(hyp)
    if not ref:
        return 0.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


def read_wav_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    if rate != 16000:
        x = resample(x, rate, 16000)
    return float_to_pcm(x)


def main(out_dir: Path) -> None:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    stt = SherpaOfflineSTT(MODELS / "asr-sensevoice-int8", kind="sensevoice",
                           lang="zh", threads=4, itn=True)
    scores = defaultdict(list)
    for item in manifest:
        hyp = stt._recognize_sync(read_wav_16k(out_dir / item["file"]))
        e = cer(item["text"], hyp)
        scores[item["voice"]].append(e)
        print(f"{item['voice']:16s} {item['file'][-7:]} CER {e * 100:5.1f}%  ← {hyp}")
    print("\n按音色平均 CER（越低越好）：")
    for voice, es in sorted(scores.items(), key=lambda kv: np.mean(kv[1])):
        print(f"  {voice:16s} {np.mean(es) * 100:5.1f}%")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
