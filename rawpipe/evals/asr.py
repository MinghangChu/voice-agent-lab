"""ASR 评测集：逐条识别，中文算 CER，英语算 WER。"""

import json
from pathlib import Path

import numpy as np

from ..audio.format import SAMPLE_RATE, SAMPLE_WIDTH, iter_frames, read_wav_16k_mono
from ..core.tracing import now
from .common import save_json
from .metrics import cer, wer


def load_asr_set(set_dir: Path) -> list[dict]:
    """读数据集目录下的 manifest.json。

    格式是一个列表（或 {"items": [...]}），每条至少要有 file 和 text：
        [{"file": "test/0000.wav", "text": "参考文本", "seconds": 10.4}]
    file 相对数据集目录（也可以写绝对路径）；seconds 可有可无，缺了按音频长度算。
    """
    path = set_dir / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"] if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"{path} 应该是列表，或包含 items 列表的对象")
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict) or "file" not in item or "text" not in item:
            raise ValueError(f"{path} 第 {i} 条缺少 file 或 text：{item!r}")
        out.append({"file": item["file"], "text": item["text"], "seconds": item.get("seconds")})
    return out


async def eval_asr_set(stt, set_dir: Path, out: Path, *, stt2=None, lang: str = "zh",
                       limit: int = 0, stt_name: str = "") -> dict:
    """逐条跑识别，和参考文本比较：中文算 CER，英语算 WER。

    stt 是流式模型（SherpaSTT），stt2 是可选的离线模型（2-pass）。两边都按整段音频喂，
    不跑 VAD——和会话里 VAD 截出一句话的口径不同，这里的数字用来比较模型本身。
    结果（含每条的参考和识别文本）写到 out/result.json。
    """
    items = load_asr_set(set_dir)
    if limit > 0:
        items = items[:limit]
    if not items:
        raise ValueError(f"{set_dir}/manifest.json 里没有样本")
    metric = wer if lang == "en" else cer
    rows = []
    for i, item in enumerate(items):
        pcm = read_wav_16k_mono(set_dir / item["file"])
        seconds = item["seconds"] if item["seconds"] is not None else len(pcm) / (SAMPLE_WIDTH * SAMPLE_RATE)
        stt.reset()
        t0 = now()
        for frame in iter_frames(pcm):
            await stt.feed(frame)
        hyp = await stt.finish()
        ms = (now() - t0) * 1000
        row = {"file": item["file"], "seconds": round(seconds, 2), "ref": item["text"],
               "hyp": hyp, "error": round(metric(item["text"], hyp), 4), "ms": round(ms, 1)}
        if stt2 is not None:
            t0 = now()
            hyp2 = await stt2.recognize(pcm)
            ms2 = (now() - t0) * 1000
            row.update({"hyp2": hyp2, "error2": round(metric(item["text"], hyp2), 4),
                        "ms2": round(ms2, 1)})
        rows.append(row)
        if (i + 1) % 20 == 0 or i + 1 == len(items):
            print(f"  {i + 1}/{len(items)}", flush=True)

    def summary(error_key: str, ms_key: str) -> dict:
        errors = [r[error_key] for r in rows]
        times = [r[ms_key] for r in rows]
        return {
            "error_mean": float(np.mean(errors)), "error_median": float(np.median(errors)),
            "ms_mean": float(np.mean(times)), "ms_p95": float(np.percentile(times, 95)),
        }

    result = {
        "set": str(set_dir), "lang": lang, "metric": "wer" if lang == "en" else "cer",
        "n": len(rows),
        "models": {"stream": stt_name or None, "two_pass": stt2.kind if stt2 is not None else None},
        "stream": summary("error", "ms"),
        "two_pass": summary("error2", "ms2") if stt2 is not None else None,
        "rows": rows,
    }
    save_json(out / "result.json", result)
    return result
