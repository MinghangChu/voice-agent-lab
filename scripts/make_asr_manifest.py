#!/usr/bin/env python3
"""从 Full-Duplex-Bench 子集生成 ASR 评测清单（manifest.json）。

子集目录的布局（v1.0 的 CANDOR / ICC / 合成子集都是这样）：

    <子集>/<编号>/input.wav          一段真人或合成的说话
    <子集>/<编号>/transcription.json 词级时间戳，[PAUSE] 这类标记不是文字

用法：

    python scripts/make_asr_manifest.py /root/autodl-tmp/voice-agent-evals/fdb/v1_0/candor_pause_handling
    python -m rawpipe --lang en eval-asr --set /root/autodl-tmp/voice-agent-evals/fdb/v1_0/candor_pause_handling

默认把 manifest.json 写在子集目录里（不在 git 仓库内）；--out 可以换个位置。
清单里的 file 用绝对路径，所以输出目录和数据集目录可以分开。
"""

import argparse
import json
from pathlib import Path


def build_manifest(subset_dir: Path) -> list[dict]:
    items = []
    for sample in sorted(subset_dir.iterdir()):
        wav, trans = sample / "input.wav", sample / "transcription.json"
        if not (sample.is_dir() and wav.is_file() and trans.is_file()):
            continue
        words = json.loads(trans.read_text(encoding="utf-8"))
        text = " ".join(w["text"] for w in words if not w["text"].startswith("["))
        if text.strip():
            items.append({"file": str(wav.resolve()), "text": text})
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 ASR 评测清单（manifest.json）")
    ap.add_argument("subset", help="Full-Duplex-Bench 子集目录（下面每个编号一个样本目录）")
    ap.add_argument("--out", help="输出目录，默认写进子集目录")
    args = ap.parse_args()

    set_dir = Path(args.subset)
    if not set_dir.is_dir():
        raise SystemExit(f"找不到目录：{set_dir}")
    items = build_manifest(set_dir)
    if not items:
        raise SystemExit(f"{set_dir} 下没有带 input.wav + transcription.json 的样本")
    out = Path(args.out) if args.out else set_dir
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(items)} 条 -> {path}")


if __name__ == "__main__":
    main()
