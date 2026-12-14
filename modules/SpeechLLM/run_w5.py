#!/usr/bin/env python3
"""W5 audio tokenizer 对比实验的命令行入口。

    python modules/SpeechLLM/run_w5.py prepare --out /tmp/w5-manifest
    python modules/SpeechLLM/run_w5.py run --limit 4 --save-audio
    python modules/SpeechLLM/run_w5.py run --out modules/SpeechLLM/results/w5-20261214
    python modules/SpeechLLM/run_w5.py report --run modules/SpeechLLM/results/w5-20261214
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from w5lab.audio_tokenizers import REGISTRY, default_models_dir  # noqa: E402
from w5lab.experiment import RunOptions, prepare, run  # noqa: E402
from w5lab.report import regenerate  # noqa: E402


def _default_out() -> Path:
    return HERE / "out" / f"w5-{datetime.now():%Y%m%d-%H%M%S}"


def _options(args: argparse.Namespace) -> RunOptions:
    return RunOptions(
        out_dir=Path(args.out),
        models=tuple(args.models) if getattr(args, "models", None) else tuple(REGISTRY),
        limit=args.limit,
        device=getattr(args, "device", "auto"),
        models_dir=(Path(args.models_dir) if getattr(args, "models_dir", None)
                    else default_models_dir()),
        eval_root=Path(args.eval_root) if args.eval_root else None,
        tts_root=Path(args.tts_root) if args.tts_root else None,
        save_audio=getattr(args, "save_audio", False),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=None)
    common.add_argument("--limit", type=int, default=None)
    common.add_argument("--eval-root", type=Path, default=None)
    common.add_argument("--tts-root", type=Path, default=None)

    prepare_parser = sub.add_parser("prepare", parents=[common],
                                    help="只生成并校验评测集清单")
    prepare_parser.set_defaults(func="prepare")

    run_parser = sub.add_parser("run", parents=[common],
                                help="跑完整矩阵并生成报表")
    run_parser.add_argument("--models", nargs="+", choices=sorted(REGISTRY), default=None)
    run_parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    run_parser.add_argument("--models-dir", type=Path, default=None)
    run_parser.add_argument("--save-audio", action="store_true")
    run_parser.set_defaults(func="run")

    report_parser = sub.add_parser("report", help="从已有 results.jsonl 重新生成报表")
    report_parser.add_argument("--run", type=Path, required=True)
    report_parser.set_defaults(func="report")

    args = parser.parse_args()
    if args.func == "report":
        regenerate(args.run)
        print(args.run / "summary.md")
        return
    if args.out is None:
        args.out = _default_out()
    if args.func == "prepare":
        clips = prepare(_options(args))
        print(f"{len(clips)} 条 -> {args.out / 'manifest.csv'}")
        return
    out = run(_options(args))
    print(out / "summary.md")


if __name__ == "__main__":
    main()
