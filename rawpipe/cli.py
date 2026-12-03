"""命令行入口。

    python -m rawpipe check tts                步骤 3c：单独验证 TTS（并生成 8 个音色的试听音频）
    python -m rawpipe make-questions           用 kokoro 生成 5 段提问音频
    python -m rawpipe check asr                步骤 3a：单独验证 ASR
    python -m rawpipe check llm                步骤 3b：单独验证 LLM
    python -m rawpipe run                      跑 5 轮，输出耗时表
    python -m rawpipe run --fake               用假服务跑（不需要模型）
    python -m rawpipe report runs/xxx/trace.jsonl   从日志重新出表
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from . import __version__, checks
from .pipeline import run_turn
from .sinks import FileSink
from .sources import FileSource
from .tracing import TraceWriter, format_table, load_traces

DEFAULT_MODELS_DIR = "/root/autodl-tmp/voice-agent-models"


def models_dir(args: argparse.Namespace) -> Path:
    return Path(args.models_dir or os.environ.get("RAWPIPE_MODELS_DIR", DEFAULT_MODELS_DIR))


def require_models(root: Path, *subs: str) -> None:
    for sub in subs:
        if not (root / sub).is_dir():
            sys.exit(f"找不到模型目录 {root / sub}，先运行 python scripts/download_models.py")


def build_services(args: argparse.Namespace):
    """返回 (stt, llm, tts)。假服务不加载模型；真服务加载一次，所有轮次共用。"""
    if args.fake:
        from .llm import FakeLLM
        from .stt import FakeSTT
        from .tts import FakeTTS
        return FakeSTT(), FakeLLM(), FakeTTS()

    from .llm import LocalQwenLLM
    from .stt import SherpaSTT
    from .tts import SherpaTTS

    root = models_dir(args)
    require_models(root, "asr-zipformer-zh-int8", "tts-kokoro-multi-lang-v1_0", "llm-qwen3-4b-instruct-2507")
    services = []
    for name, fn in (
        ("ASR", lambda: SherpaSTT(root / "asr-zipformer-zh-int8")),
        ("LLM", lambda: LocalQwenLLM(root / "llm-qwen3-4b-instruct-2507")),
        ("TTS", lambda: SherpaTTS(root / "tts-kokoro-multi-lang-v1_0", speaker=args.speaker)),
    ):
        t0 = time.perf_counter()
        obj = fn()
        extra = f"，权重显存 {obj.vram_gb:.2f}GB" if hasattr(obj, "vram_gb") else ""
        print(f"[加载] {name} {time.perf_counter() - t0:.1f}s{extra}", flush=True)
        services.append(obj)
    return tuple(services)


def cmd_run(args: argparse.Namespace) -> None:
    stt, llm, tts = build_services(args)
    out = Path(args.out) / time.strftime("%m%d-%H%M%S")
    questions = sorted(Path(args.questions).glob("*.wav"))
    if not questions:
        sys.exit(f"{args.questions} 下没有 WAV 文件")
    realtime = not args.no_realtime
    writer = TraceWriter(out / "trace.jsonl")

    async def main() -> None:
        for i, wav in enumerate(questions, 1):
            print(f"\n第 {i} 轮：{wav.name}")
            source = FileSource(wav, realtime=realtime)
            sink = FileSink(out / f"reply_{i}.wav", tts.sample_rate, realtime=realtime)
            trace = await run_turn(i, source, stt, llm, tts, sink,
                                   split_kwargs={"first_max": args.first_max, "soft_min": args.soft_min})
            writer.write(trace)
            print(f"  识别：{trace.text.get('asr_text', '')!r}")
            if "partial_first" in trace.text:
                print(f"  首个 partial：{trace.text['partial_first']!r}")
            print(f"  回复：{trace.text.get('reply_raw', '')!r}")
            if "note" in trace.text:
                print(f"  备注：{trace.text['note']}")

    asyncio.run(main())
    writer.close()
    print(f"\n日志和回复音频：{out}\n")
    print(format_table(load_traces(out / "trace.jsonl")))


def cmd_report(args: argparse.Namespace) -> None:
    print(format_table(load_traces(args.trace)))


def cmd_check(args: argparse.Namespace) -> None:
    root = models_dir(args)
    if args.what == "tts":
        require_models(root, "tts-kokoro-multi-lang-v1_0")
        asyncio.run(checks.check_tts(root, args.speaker, Path(args.out)))
    elif args.what == "asr":
        require_models(root, "asr-zipformer-zh-int8")
        asyncio.run(checks.check_asr(root, Path(args.questions), realtime=not args.no_realtime))
    else:
        require_models(root, "llm-qwen3-4b-instruct-2507")
        asyncio.run(checks.check_llm(root))


def cmd_make_questions(args: argparse.Namespace) -> None:
    root = models_dir(args)
    require_models(root, "tts-kokoro-multi-lang-v1_0")
    checks.make_questions(root, args.speaker, Path(args.out))


def main() -> None:
    ap = argparse.ArgumentParser(prog="rawpipe", description="W1 裸写最小级联语音链路")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--models-dir", help=f"模型目录，默认 $RAWPIPE_MODELS_DIR 或 {DEFAULT_MODELS_DIR}")
    ap.add_argument("--speaker", default="zf_xiaoxiao", help="kokoro 中文音色（默认 zf_xiaoxiao）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="跑多轮语音问答")
    p.add_argument("--questions", default="data/questions", help="提问 WAV 所在目录")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--fake", action="store_true", help="用假服务跑，不加载模型")
    p.add_argument("--no-realtime", action="store_true", help="不按实时速度采集和播放（更快，但排队数据失真）")
    p.add_argument("--first-max", type=int, default=24, help="首句最长多少字，到了还没遇到标点才硬切")
    p.add_argument("--soft-min", type=int, default=2, help="首句在逗号前至少多少字才切（2 = 见逗号就切）")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="从 trace.jsonl 重新出耗时表")
    p.add_argument("trace")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("check", help="单独验证一个模块")
    p.add_argument("what", choices=["asr", "llm", "tts"])
    p.add_argument("--questions", default="data/questions")
    p.add_argument("--out", default="runs/tts_check")
    p.add_argument("--no-realtime", action="store_true")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("make-questions", help="用 kokoro 生成 5 段提问音频")
    p.add_argument("--out", default="data/questions")
    p.set_defaults(fn=cmd_make_questions)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
