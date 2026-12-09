"""命令行入口。

    python -m rawpipe check tts                步骤 3c：单独验证 TTS（并生成 8 个音色的试听音频）
    python -m rawpipe make-questions           用 kokoro 生成 5 段提问音频
    python -m rawpipe check asr                步骤 3a：单独验证 ASR
    python -m rawpipe check llm                步骤 3b：单独验证 LLM
    python -m rawpipe run                      跑 5 轮，输出耗时表
    python -m rawpipe --tts-backend torch run   TTS 走 GPU 版 kokoro（默认 auto：有 torch 模型就用）
    python -m rawpipe run --fake               用假服务跑（不需要模型）
    python -m rawpipe report runs/xxx/trace.jsonl   从日志重新出表

W2（端点检测与打断）：

    python -m rawpipe check vad                 单独验证 VAD（W2 步骤 1）
    python -m rawpipe session <wav>             连续会话：几句话就回复几次，播放中开口就打断
    python -m rawpipe make-endpoint-set         生成端点测试集（30 句合成音 + 静音）
    python -m rawpipe make-bargein-set          生成打断测试集（10 例）
    python -m rawpipe eval-sweep               离线扫参：min_silence × 阈值
    python -m rawpipe eval-endpoint            端点集跑数：截断率、误断率、端点延迟
    python -m rawpipe eval-bargein             打断集跑数：10 次主动打断
    python -m rawpipe eval-echo                回声对照组：会不会自己打断自己
    python -m rawpipe eval-asr --set <目录>    ASR 评测集：逐条算 CER（中文）/ WER（英语）
"""

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from . import __version__, checks, evals
from .audio import read_wav_16k_mono
from .config import RawpipeConfig, find_config_path, load_config
from .tts import KOKORO_TORCH_MODEL
from .pipeline import run_turn
from . import server
from .session import BargeGuard, run_session
from .sinks import FileSink
from .sim import SimMic
from .sources import FileSource
from .tracing import TraceWriter, format_session_table, format_table, load_traces

DEFAULT_MODELS_DIR = "/root/autodl-tmp/voice-agent-models"


def models_dir(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "models_dir", None) or os.environ.get("RAWPIPE_MODELS_DIR", DEFAULT_MODELS_DIR))


def require_models(root: Path, *subs: str) -> None:
    for sub in subs:
        if not (root / sub).is_dir():
            sys.exit(f"找不到模型目录 {root / sub}，先运行 python scripts/download_models.py")


def resolve_tts_backend(root: Path, requested: str) -> str:
    """auto：有 torch 版模型和依赖就用 torch（GPU），否则保持 sherpa（CPU）。"""
    if requested != "auto":
        return requested
    d = root / "tts-kokoro-82m-torch"
    if not (d / "config.json").is_file() or not (d / KOKORO_TORCH_MODEL).is_file():
        return "sherpa"
    try:
        import kokoro  # noqa: F401
    except ImportError:
        print("[TTS] 找不到 kokoro 依赖，回退 sherpa；pip install -r requirements.txt", file=sys.stderr)
        return "sherpa"
    return "torch"


def build_services(args: argparse.Namespace):
    """返回 (stt, llm, tts)。假服务不加载模型；真服务加载一次，所有轮次共用。"""
    if getattr(args, "fake", False):
        from .llm import FakeLLM
        from .stt import FakeSTT
        from .tts import FakeTTS
        return FakeSTT(), FakeLLM(), FakeTTS()

    from .llm import LocalQwenLLM, system_prompt
    from .stt import SherpaSTT

    root = models_dir(args)
    lang = getattr(args, "lang", "zh") or "zh"
    backend = resolve_tts_backend(root, getattr(args, "tts_backend", "auto"))
    if lang == "en" and backend != "torch":
        # 英语音色只有 torch 版的音色文件；sherpa 那份是按中文配置的（cmn + 中文数字规则）
        sys.exit("英语目前只支持 torch 版 kokoro：模型没下齐的话先运行 "
                 "python scripts/download_models.py --only tts-torch --only tts-en-voices")
    tts_dir = "tts-kokoro-82m-torch" if backend == "torch" else "tts-kokoro-multi-lang-v1_0"
    asr_dir = "asr-zipformer-en-int8" if lang == "en" else "asr-zipformer-zh-int8"
    require_models(root, asr_dir, tts_dir, "llm-qwen3-4b-instruct-2507")

    def make_tts():
        if backend == "torch":
            from .tts import KokoroTorchTTS
            return KokoroTorchTTS(root / tts_dir, speaker=args.speaker, lang=lang,
                                  device=getattr(args, "tts_device", "cuda"))
        from .tts import SherpaTTS
        return SherpaTTS(root / tts_dir, speaker=args.speaker)

    services = []
    for name, fn in (
        ("ASR", lambda: SherpaSTT(root / asr_dir, lang=lang)),
        ("LLM", lambda: LocalQwenLLM(root / "llm-qwen3-4b-instruct-2507",
                                     system_prompt=system_prompt(lang, getattr(args, "long_replies", False)))),
        ("TTS", make_tts),
    ):
        t0 = time.perf_counter()
        obj = fn()
        extra = f"，权重显存 {obj.vram_gb:.2f}GB" if hasattr(obj, "vram_gb") else ""
        if hasattr(obj, "device"):
            extra += f"，设备 {obj.device}"
        print(f"[加载] {name} {time.perf_counter() - t0:.1f}s{extra}", flush=True)
        services.append(obj)
    return tuple(services)


# 二次识别（--asr-2pass）：模型名 -> 相对 models-dir 的目录
ASR2_DIRS = {"sensevoice": "asr-sensevoice-int8", "paraformer": "asr-paraformer-zh-int8"}


def build_stt2(args: argparse.Namespace):
    """按 --asr-2pass 建离线识别模型。none 返回 None（只用流式识别）。"""
    kind = getattr(args, "asr_2pass", "none") or "none"
    if kind == "none" or getattr(args, "fake", False):
        return None                     # 假服务模式不加载模型
    lang = getattr(args, "lang", "zh") or "zh"
    if kind == "paraformer" and lang != "zh":
        sys.exit("Paraformer 只有中文模型，英语请用 --asr-2pass sensevoice")
    root = models_dir(args)
    require_models(root, ASR2_DIRS[kind])
    from .stt import SherpaOfflineSTT
    t0 = time.perf_counter()
    stt2 = SherpaOfflineSTT(root / ASR2_DIRS[kind], kind=kind, lang=lang,
                            threads=getattr(args, "asr_2pass_threads", 4),
                            itn=getattr(args, "asr_2pass_itn", None))
    print(f"[加载] 二次识别 {kind} {time.perf_counter() - t0:.1f}s", flush=True)
    return stt2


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
                                   split_kwargs=splitter_kwargs(args))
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
        backend = resolve_tts_backend(root, args.tts_backend)
        sub = "tts-kokoro-82m-torch" if backend == "torch" else "tts-kokoro-multi-lang-v1_0"
        require_models(root, sub)
        asyncio.run(checks.check_tts(root, args.speaker, Path(args.out),
                                     backend=backend, device=args.tts_device))
    elif args.what == "asr":
        require_models(root, "asr-zipformer-zh-int8")
        asyncio.run(checks.check_asr(root, Path(args.questions), realtime=not args.no_realtime,
                                     stt2=build_stt2(args)))
    elif args.what == "vad":
        require_models(root, "vad-silero")
        wavs = sorted(Path(args.questions).glob("*.wav"))
        if not wavs:
            sys.exit(f"{args.questions} 下没有 WAV 文件")
        checks.check_vad(root, wavs)
    else:
        require_models(root, "llm-qwen3-4b-instruct-2507")
        asyncio.run(checks.check_llm(root))


def cmd_make_questions(args: argparse.Namespace) -> None:
    root = models_dir(args)
    backend = resolve_tts_backend(root, args.tts_backend)
    sub = "tts-kokoro-82m-torch" if backend == "torch" else "tts-kokoro-multi-lang-v1_0"
    require_models(root, sub)
    checks.make_questions(root, args.speaker, Path(args.out),
                          backend=backend, device=args.tts_device)


def build_parser(cfg: RawpipeConfig | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rawpipe", description="裸写语音链路：W1 级联闭环，W2 端点检测与打断")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config",
                    help="YAML 配置文件；也可用环境变量 RAWPIPE_CONFIG。命令行显式参数优先")
    ap.add_argument("--models-dir", help=f"模型目录，默认 $RAWPIPE_MODELS_DIR 或 {DEFAULT_MODELS_DIR}")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh",
                    help="对话语言（默认 zh）。en 换成英语流式识别、英语音色和英语提示词，"
                         "切句器按词切；模型要先下好（见 README「英语模式」）")
    ap.add_argument("--speaker", help="kokoro 音色（默认：中文 zf_xiaoxiao，英语 af_heart）")
    ap.add_argument("--tts-backend", choices=["auto", "sherpa", "torch"], default="auto",
                    help="TTS 后端：auto（有 torch 模型就用 GPU，否则 sherpa）/ sherpa（CPU）/ torch（GPU）")
    ap.add_argument("--tts-device", choices=["cuda", "cpu", "auto"], default="cuda",
                    help="torch 后端的设备（默认 cuda；不可用时自动回退 CPU）")
    if cfg is not None:
        ap.set_defaults(lang=cfg.general.lang, speaker=cfg.tts.speaker,
                        tts_backend=cfg.tts.backend, tts_device=cfg.tts.device)
        if cfg.models.root is not None:
            ap.set_defaults(models_dir=cfg.models.root)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="跑多轮语音问答")
    p.add_argument("--questions", default="data/questions", help="提问 WAV 所在目录")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, default=False, help="用假服务跑，不加载模型")
    p.add_argument("--no-realtime", action="store_true", help="不按实时速度采集和播放（更快，但排队数据失真）")
    p.add_argument("--first-max", type=int, default=24, help="首句最长多少字，到了还没遇到标点才硬切")
    p.add_argument("--soft-min", type=int, default=2, help="首句在逗号前至少多少字才切（2 = 见逗号就切）")
    if cfg is not None:
        p.set_defaults(first_max=cfg.splitter.first_max if cfg.splitter.first_max is not None else 24,
                       soft_min=cfg.splitter.soft_min)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="从 trace.jsonl 重新出耗时表")
    p.add_argument("trace")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("check", help="单独验证一个模块")
    p.add_argument("what", choices=["asr", "llm", "tts", "vad"])
    p.add_argument("--questions", default="data/questions")
    p.add_argument("--out", default="runs/tts_check")
    p.add_argument("--no-realtime", action="store_true")
    add_asr2_args(p, default="none", cfg=cfg)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("make-questions", help="用 kokoro 生成 5 段提问音频")
    p.add_argument("--out", default="data/questions")
    p.set_defaults(fn=cmd_make_questions)

    add_w2_parsers(sub, cfg)
    add_eval_asr_parser(sub, cfg)
    if cfg is not None:
        for command in sub.choices.values():
            if command.get_default("fake") is False:
                command.set_defaults(fake=cfg.general.fake)
    return ap


def main() -> None:
    try:
        cfg = load_config(find_config_path(sys.argv[1:]))
    except (OSError, ValueError) as exc:
        sys.exit(f"配置读取失败：{exc}")

    args = build_parser(cfg).parse_args()
    if args.speaker is None:
        from .tts import default_speaker
        args.speaker = default_speaker(args.lang)
    args.fn(args)


if __name__ == "__main__":
    main()


# ==================================================================== W2：端点检测与打断

def parse_segments(text: str) -> list[tuple[float, float]]:
    """'1-3,6-8.5' -> [(1, 3), (6, 8.5)]。FakeVAD 的脚本用。"""
    if not text:
        sys.exit("--vad fake 需要用 --vad-script 给出哪几段是语音，比如 '1-3,6-8.5'")
    out = []
    for part in text.split(","):
        a, b = part.split("-")
        out.append((float(a), float(b)))
    return out


def build_vad(args: argparse.Namespace):
    if args.vad == "fake":
        from .vad import FakeVAD
        return FakeVAD(parse_segments(args.vad_script))
    if args.vad == "energy":
        from .vad import EnergyVAD
        return EnergyVAD()
    from .vad import SileroVAD
    root = models_dir(args)
    require_models(root, "vad-silero")
    return SileroVAD(root / "vad-silero" / "model.onnx", threshold=args.threshold)


def build_guard(args: argparse.Namespace, **override) -> BargeGuard:
    """防自打断的三层。命令行里的三个 --no-* 各关掉一层。"""
    kw = {
        "min_speech_sec": args.guard_min_speech,
        "vad_threshold": None if args.no_threshold else args.guard_threshold,
        "min_dbfs": None if args.no_energy else args.guard_db,
    }
    kw.update(override)
    return BargeGuard(**kw)


def parse_db(text: str) -> float | None:
    """'-30' -> -30.0；'off' / 'none' -> None（不放回声）。"""
    return None if text.lower() in ("off", "none") else float(text)


def live_printer(t0: float):
    """把每一次状态迁移打印出来。"""
    def on_event(kind: str, trace) -> None:
        log = trace.text.get("state_log") if trace is not None else None
        if log and log[-1][2] == kind:                 # 没有引起状态变化的事件不打印
            _, old, _, new = log[-1]
            print(f"  [{time.perf_counter() - t0:6.2f}s] {old} ──{kind}──► {new}", flush=True)
    return on_event


def out_dir(base: str, name: str) -> Path:
    path = Path(base) / name / time.strftime("%m%d-%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    return path


def cmd_session(args: argparse.Namespace) -> None:
    """连续会话：输入一个长 WAV（里面有几句话，中间有静音），输出每一轮的日志和耗时表。"""
    stt, llm, tts = build_services(args)
    stt2 = build_stt2(args)
    vad = build_vad(args)
    eot, eot_policy = build_eot(args)
    out = out_dir(args.out, "session")
    mic = SimMic(read_wav_16k_mono(args.wav), echo_db=parse_db(args.echo_db))
    sink = FileSink(out / "reply.wav", tts.sample_rate, realtime=True, on_play=mic.heard)
    t0 = time.perf_counter()
    print(f"VAD={args.vad}  min_silence={args.min_silence}s  回声={args.echo_db}dB  "
          f"端点模型={eot_label(args)}  二次识别={stt2.kind if stt2 else 'none'}  输出：{out}", flush=True)

    records = asyncio.run(run_session(
        mic, stt, llm, tts, sink, vad, split_kwargs=splitter_kwargs(args),
        min_speech_sec=args.min_speech, min_silence_sec=args.min_silence, guard=build_guard(args),
        entity_hold=args.entity_hold, entity_silence_sec=args.entity_silence,
        eot=eot, eot_policy=eot_policy, two_pass=stt2, lang=args.lang,
        on_event=live_printer(t0)))
    writer = TraceWriter(out / "trace.jsonl")
    for r in records:
        writer.write(r)
    writer.close()
    from .evals import write_wav
    write_wav(out / "mic.wav", mic.heard_pcm)          # 麦克风实际听到的（用户声 + 回声）

    print()
    for r in records:
        line = f"第 {r.turn_id} 轮：识别 {r.text.get('asr_text', '')!r}"
        if r.text.get("interrupted"):
            info = r.text["interrupt"]
            line += f"  【被打断】播出去 {info['reply_spoken']!r}，清掉 {info['dropped_sec']}s"
        elif "note" in r.text:
            line += f"  （{r.text['note']}）"
        print(line)
        if not r.text.get("interrupted") and "play_last" in r.events:
            print(f"          回复 {r.text.get('reply_raw', '')!r}")
    print(f"\n日志、回复音频、麦克风听到的音频：{out}\n")
    print(format_session_table([r.to_dict() for r in records]))


def cmd_serve(args: argparse.Namespace) -> None:
    """浏览器实时对话：麦克风和扬声器在自己电脑上，模型在服务器上。"""
    stt, llm, tts = build_services(args)
    stt2 = build_stt2(args)
    vad = build_vad(args)
    eot, eot_policy = build_eot(args)
    kw = dict(out=args.out, split_kwargs=splitter_kwargs(args),
              min_speech_sec=args.min_speech, min_silence_sec=args.min_silence, guard=build_guard(args),
              entity_hold=args.entity_hold, entity_silence_sec=args.entity_silence,
              eot=eot, eot_policy=eot_policy, two_pass=stt2, lang=args.lang)
    try:
        asyncio.run(server.serve_forever(args.host, args.port, stt, llm, tts, vad,
                                         on_event=live_printer(time.perf_counter()), **kw))
    except KeyboardInterrupt:
        print("\n已停止")


def cmd_make_endpoint_set(args: argparse.Namespace) -> None:
    root = models_dir(args)
    require_models(root, "tts-kokoro-multi-lang-v1_0", "vad-silero")
    ds = evals.make_endpoint_set(root, Path(args.out))
    n_pause = sum(1 for u in ds["utterances"] if u["has_pause"])
    print(f"{len(ds['utterances'])} 句，其中 {n_pause} 句带句中停顿；整段 {ds['seconds']:.0f}s，"
          f"oracle 检出 {len(ds['speech'])} 段语音 -> {args.out}")


def cmd_make_bargein_set(args: argparse.Namespace) -> None:
    root = models_dir(args)
    require_models(root, "tts-kokoro-multi-lang-v1_0")
    cases = evals.make_bargein_set(root, Path(args.out))
    print(f"{len(cases)} 例 -> {args.out}")
    for c in cases:
        print(f"  {c['id']:2d}  播出 {c['offset']}s 后插话：{c['interrupt']}")


def cmd_eval_sweep(args: argparse.Namespace) -> None:
    """离线扫参，不加载识别、大模型、合成，几秒钟跑完。"""
    from .vad import SileroVAD
    root = models_dir(args)
    require_models(root, "vad-silero")
    set_dir = Path(args.set)
    ds = evals.load_endpoint_set(set_dir)
    pcm = read_wav_16k_mono(set_dir / "session.wav")
    rows = evals.sweep_endpoint(pcm, root / "vad-silero" / "model.onnx", ds,
                                silences=[float(x) for x in args.silences.split(",")],
                                thresholds=[float(x) for x in args.thresholds.split(",")])
    header = ("阈值", "min_silence", "截断率", "误断率", "端点延迟ms", "开口延迟ms", "截断的句子")
    print(("%-6s %-12s %-8s %-8s %-11s %-11s %s" % header))
    for r in rows:
        lat = "-" if r["ep_latency_ms"] is None else f"{r['ep_latency_ms']:.0f}"
        on = "-" if r["onset_delay_ms"] is None else f"{r['onset_delay_ms']:.0f}"
        print("%-6s %-12s %-8s %-8s %-11s %-11s %s" % (
            r["threshold"], r["min_silence"], f"{r['truncation_rate']:.1%}", f"{r['false_rate']:.1%}",
            lat, on, " ".join(x[:-4] for x in r["truncated"]) or "-"))
    print("\n截断率 = 截断的句数 / 30；误断率 = 误触发次数 / 静音区间数（oracle 语音段数 + 1）")
    out = out_dir(args.out, "sweep")
    evals.save_json(out / "sweep.json", rows)
    print(f"结果：{out / 'sweep.json'}")


def cmd_eval_endpoint(args: argparse.Namespace) -> None:
    stt, llm, tts = build_services(args)
    stt2 = build_stt2(args)
    vad = build_vad(args)
    out = out_dir(args.out, "endpoint")
    eot, eot_policy = build_eot(args)
    print(f"min_silence={args.min_silence}s  阈值={args.threshold}  回声={args.echo_db}dB  "
          f"端点模型={eot_label(args)}  二次识别={stt2.kind if stt2 else 'none'}  输出：{out}", flush=True)
    score = asyncio.run(evals.eval_endpoint(
        stt, llm, tts, vad, Path(args.set), out, min_silence=args.min_silence, min_speech=args.min_speech,
        echo_db=parse_db(args.echo_db), guard=build_guard(args),
        entity_hold=args.entity_hold, entity_silence_sec=args.entity_silence,
        split_kwargs=splitter_kwargs(args), eot=eot, eot_policy=eot_policy, two_pass=stt2, lang=args.lang))
    print()
    print(score["table"])
    print(f"\n共 {score['turns']} 轮，自打断 {score['self_interrupts']} 次")
    print(f"截断 {len(score['truncated'])}/{score['n']}（{score['truncation_rate']:.1%}）"
          f"{'：' + ' '.join(score['truncated']) if score['truncated'] else ''}")
    print(f"误触发 {score['false_triggers']}/{score['n_silence']} 个静音区间（{score['false_rate']:.1%}）")
    if score["missed"]:
        print(f"漏检（整句没检出开口）：{score['missed']}")
    lat = score["ep_latency_ms"]
    print(f"端点延迟均值 {lat:.0f}ms，开口延迟均值 {score['onset_delay_ms']:.0f}ms" if lat is not None else "没有完整说完的句子")
    print(f"电平：用户声 {score['user_dbfs']}dBFS，回声 {score['echo_dbfs']}dBFS")
    print(f"结果：{out / 'score.json'}")


def cmd_eval_bargein(args: argparse.Namespace) -> None:
    args.long_replies = not args.short_replies      # 要在加载模型之前定下来
    stt, llm, tts = build_services(args)
    stt2 = build_stt2(args)
    vad = build_vad(args)
    out = out_dir(args.out, "bargein")
    cases = evals.load_bargein_set(Path(args.set))
    ids = [int(x) for x in args.cases.split(",")] if args.cases else [c["id"] for c in cases]
    print(f"回声={args.echo_db}dB  输出：{out}", flush=True)
    results = []
    for case in cases:
        if case["id"] not in ids:
            continue
        r = asyncio.run(evals.run_bargein_case(
            stt, llm, tts, vad, case, Path(args.set), out, echo_db=parse_db(args.echo_db),
            guard=build_guard(args), min_silence=args.min_silence, min_speech=args.min_speech,
            entity_hold=args.entity_hold, entity_silence_sec=args.entity_silence,
            split_kwargs=splitter_kwargs(args), two_pass=stt2))
        results.append(r)
        print(f"  {r['id']:2d}  播出 {r['offset']}s 后插话：" + _case_line(r), flush=True)
    evals.save_json(out / "bargein.json", results)
    print()
    row_fmt = "%-4s %-7s %-8s %-8s %-7s %-7s %-8s %-8s %-5s %s"
    print(row_fmt % ("例", "播出s", "判开口", "停播", "清掉s", "字错率", "LLM停", "TTS停", "成功", "说明"))
    for r in results:
        print(row_fmt % _case_row(r))
    print("\n判开口 / 停播 / LLM停 / TTS停 的单位是 ms，从插话进入麦克风的那一刻起算；"
          "成功要同时满足：停播 ≤500ms、新回复播出的帧数等于产出的帧数、字错误率 ≤20%、新回复播完")
    n_ok = sum(1 for r in results if r["success"])
    print(f"\n主动打断成功 {n_ok}/{len(results)}")
    print(f"结果：{out / 'bargein.json'}")


def _opt(x, fmt="{:.0f}"):
    return "-" if x is None else fmt.format(x)


def _case_line(r: dict) -> str:
    if not r["success"]:
        return "失败：" + "；".join(r["fail"])
    return (f"停播 {r['stop_ms']}ms，清掉 {r['dropped_sec']}s，"
            f"识别 {r['asr_text']!r}（字错误率 {r['cer']:.0%}），新回复 {r['played_sec']}s 播完")


def _case_row(r: dict) -> tuple:
    return (r["id"], r["offset"], _opt(r.get("detect_ms")), _opt(r.get("stop_ms")),
            _opt(r.get("dropped_sec"), "{:.1f}"), _opt(r.get("cer"), "{:.0%}"),
            _opt(r.get("llm_stop_ms")), _opt(r.get("tts_stop_ms")),
            "是" if r["success"] else "否", "；".join(r["fail"]) or "-")


def cmd_eval_echo(args: argparse.Namespace) -> None:
    """对照组：只放回声、不插话。--layers 把关口的几层逐个关掉，看各层的作用。"""
    asyncio.run(_echo_main(args))


async def _echo_main(args: argparse.Namespace) -> None:
    args.long_replies = not args.short_replies
    stt, llm, tts = build_services(args)
    stt2 = build_stt2(args)
    set_dir = Path(args.set)
    question = read_wav_16k_mono(set_dir / evals.load_bargein_set(set_dir)[0]["question_file"])

    async def run_all(configs: list[tuple[str, float | None, BargeGuard | None]], out: Path) -> list[dict]:
        results = []
        for label, echo_db, guard in configs:
            vad = build_vad(args)
            r = await evals.run_echo_control(stt, llm, tts, vad, question, out, echo_db=echo_db, guard=guard,
                                             min_silence=args.min_silence, min_speech=args.min_speech,
                                             entity_hold=args.entity_hold,
                                             entity_silence_sec=args.entity_silence,
                                             split_kwargs=splitter_kwargs(args), two_pass=stt2)
            r["label"] = label
            results.append(r)
            print(f"  {label:<22s} 回声电平 {r['echo_dbfs']:6.1f}dBFS  回复 {r['reply_sec']:4.1f}s  "
                  f"自打断：{'是' if r['self_interrupted'] else '否'}"
                  f"{'' if r['completed'] or r['self_interrupted'] else '  （没播完）'}", flush=True)
        return results

    out = out_dir(args.out, "echo")
    results = []
    if args.layers:
        db = parse_db(args.echo_db)
        base = build_guard(args)
        configs = [("关口都开", db, base),
                   ("关掉能量门槛", db, BargeGuard(**{**base.__dict__, "min_dbfs": None})),
                   ("关掉防抖", db, BargeGuard(**{**base.__dict__, "min_speech_sec": 0.12})),
                   ("关掉尾音把关", db, BargeGuard(**{**base.__dict__, "tail_sec": 0.0})),
                   ("全部关掉", db, BargeGuard(min_speech_sec=0.12, vad_threshold=None, min_dbfs=None, tail_sec=0.0))]
        print(f"回声 {args.echo_db}dB，逐层关闭。输出：{out}", flush=True)
        results += await run_all(configs, out)
    else:
        dbs = [parse_db(x) for x in args.db.split(",")]
        print(f"回声衰减从 {dbs[0]}dB 到 {dbs[-1]}dB。输出：{out}", flush=True)
        results += await run_all([(f"回声 {db}dB", db, build_guard(args)) for db in dbs], out)
    bad = [r for r in results if r["self_interrupted"]]
    print(f"\n自打断 {len(bad)}/{len(results)} 次" + ("" if not bad else "：" + "、".join(r["label"] for r in bad)))
    print(f"结果：{out / 'echo.json'}")
    evals.save_json(out / "echo.json", results)


def cmd_eval_asr(args: argparse.Namespace) -> None:
    """ASR 评测集：逐条识别，中文算 CER、英语算 WER；可选同时跑二次识别。"""
    root = models_dir(args)
    lang = args.lang or "zh"
    asr_dir = "asr-zipformer-en-int8" if lang == "en" else "asr-zipformer-zh-int8"
    require_models(root, asr_dir)
    set_dir = Path(args.set)
    if not (set_dir / "manifest.json").is_file():
        sys.exit(f"{set_dir} 下没有 manifest.json（每项至少要有 file 和 text）")
    from .stt import SherpaSTT
    t0 = time.perf_counter()
    stt = SherpaSTT(root / asr_dir, lang=lang)
    print(f"[加载] 流式识别 {asr_dir} {time.perf_counter() - t0:.1f}s", flush=True)
    stt2 = build_stt2(args)
    out = out_dir(args.out, "asr")
    metric_label = "词错误率" if lang == "en" else "字错误率"
    print(f"数据集={set_dir}  语言={lang}  指标={metric_label}  "
          f"二次识别={stt2.kind if stt2 else 'none'}  输出：{out}", flush=True)
    result = asyncio.run(evals.eval_asr_set(stt, set_dir, out, stt2=stt2, lang=lang,
                                            limit=args.limit, stt_name=asr_dir))
    print()
    print(_asr_table(result, metric_label))
    print()
    print(_asr_summary(result, metric_label))
    if args.errors:
        def error_of(row: dict) -> float:
            return row.get("error2", row["error"])      # 有二次识别时按最终结果排序

        bad = sorted((r for r in result["rows"] if error_of(r) > 0),
                     key=lambda r: -error_of(r))[:args.errors]
        if bad:
            print(f"\n错误最多的 {len(bad)} 条：")
            for row in bad:
                print(f"\n{row['file']}  {metric_label} {error_of(row):.1%}")
                print(f"  参考：{row['ref']}")
                print(f"  识别：{row['hyp']}")
                if "hyp2" in row:
                    print(f"  二次：{row['hyp2']}")
    print(f"\n结果：{out / 'result.json'}")


def _disp_width(s: str) -> int:
    """中文一个字占两列宽，按显示宽度对齐。"""
    return sum(2 if ord(c) > 0x2E7F else 1 for c in s)


def _show_file(path: str) -> str:
    """表里只显示路径的最后两段，绝对路径太长会把表撑开（result.json 里保留完整路径）。"""
    p = Path(path)
    return "/".join(p.parts[-2:]) if p.is_absolute() else path


def _asr_table(result: dict, metric_label: str) -> str:
    two = result["two_pass"] is not None
    header = ["序号", "文件", "时长s", f"流式{metric_label}", "流式ms"]
    if two:
        header += [f"二次{metric_label}", "二次ms"]
    body = []
    for i, row in enumerate(result["rows"], 1):
        cells = [str(i), _show_file(row["file"]), f"{row['seconds']:.1f}",
                 f"{row['error']:.1%}", f"{row['ms']:.0f}"]
        if two:
            cells += [f"{row['error2']:.1%}", f"{row['ms2']:.0f}"]
        body.append(cells)
    widths = [max(_disp_width(s) for s in col) + 2 for col in zip(header, *body)]
    lines = ["".join(s + " " * (w - _disp_width(s)) for s, w in zip(row, widths))
             for row in [header, *body]]
    return "\n".join(lines)


def _asr_summary(result: dict, metric_label: str) -> str:
    lines = []
    for label, key in (("流式", "stream"), ("二次", "two_pass")):
        stats = result.get(key)
        if stats is None:
            continue
        lines.append(f"n={result['n']}  {label}{metric_label} 均值 {stats['error_mean']:.1%}  "
                     f"中位 {stats['error_median']:.1%}  "
                     f"耗时均值 {stats['ms_mean']:.0f}ms  P95 {stats['ms_p95']:.0f}ms")
    return "\n".join(lines)


def splitter_kwargs(args: argparse.Namespace) -> dict:
    """切句器的参数，按语言取默认值。命令行给了就以命令行为准。"""
    lang = getattr(args, "lang", "zh") or "zh"
    kw = {"first_max": args.first_max if args.first_max is not None else (16 if lang == "en" else 24),
          "soft_min": args.soft_min if args.soft_min is not None else 2}
    if lang == "en":
        kw["by_word"] = True
    return kw


def eot_label(args: argparse.Namespace) -> str:
    """日志里怎么写当前用的端点模型。"""
    return "none" if args.eot_model in (None, "none") else (
        f"{args.eot_model}（静音 {args.eot_pause}s 后开始判断，阈值 {args.eot_threshold}）")


def build_eot(args: argparse.Namespace):
    """按 --eot-model / 配置建语义端点模型。默认不开（None），这时只按静音时长判说完。"""
    from .eot import EOTPolicy, build_eot as _build
    policy = EOTPolicy(pause_sec=args.eot_pause, recheck_sec=args.eot_recheck, threshold=args.eot_threshold)
    if args.eot_model in (None, "none"):
        return None, policy
    try:
        model = _build(
            args.eot_model,
            models_dir(args),
            device=getattr(args, "eot_device", "cuda"),
            fast=getattr(args, "eot_fast", True),
            model_dir=getattr(args, "eot_model_dir", "voxturn"),
            backbone_dir=getattr(args, "eot_backbone_dir", "qwen3-asr-0.6b-hf"),
        )
    except FileNotFoundError as e:
        root = models_dir(args)
        model_dir = getattr(args, "eot_model_dir", "voxturn")
        backbone_dir = getattr(args, "eot_backbone_dir", "qwen3-asr-0.6b-hf")
        sys.exit(f"端点模型没下齐：{e}\n"
                 f"需要 {root / model_dir}（hf download AustinXiao/voxturn）和 "
                 f"{root / backbone_dir}（hf download Qwen/Qwen3-ASR-0.6B-hf），"
                 "下载前先设 HF_ENDPOINT=https://hf-mirror.com")
    print(f"[加载] 端点模型 {args.eot_model}：权重显存 {model.vram_gb:.2f}GB，设备 {model.device}", flush=True)
    return model, policy


def add_asr2_args(p, default: str = "none", cfg: RawpipeConfig | None = None) -> None:
    """二次识别的三个参数。session / serve / eval-* / check asr 共用。"""
    p.add_argument("--asr-2pass", choices=["none", "sensevoice", "paraformer"], default=default,
                   help="二次识别：判说完后把整句音频交给离线模型再识别一遍，用它去回复"
                        "（默认 none，只用流式；paraformer 只有中文）")
    p.add_argument("--asr-2pass-threads", type=int, default=4, help="二次识别的线程数（默认 4）")
    p.add_argument("--asr-2pass-itn", action=argparse.BooleanOptionalAction, default=None,
                   help="二次识别的数字规整（ITN）；默认中文开、英语关")
    if cfg is not None:
        p.set_defaults(asr_2pass=cfg.asr.two_pass, asr_2pass_threads=cfg.asr.threads,
                       asr_2pass_itn=cfg.asr.itn)


def add_session_args(p, cfg: RawpipeConfig | None = None) -> None:
    p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--vad", choices=["silero", "energy", "fake"], default="silero", help="VAD 实现（默认 silero）")
    p.add_argument("--vad-script", default="", help="--vad fake 时哪几段是语音，比如 '1-3,6-8.5'")
    p.add_argument("--threshold", type=float, default=0.5, help="Silero 的有声阈值（默认 0.5）")
    p.add_argument("--min-speech", type=float, default=0.12, help="连续有声多久才算开口（默认 0.12s）")
    p.add_argument("--min-silence", type=float, default=2.0, help="开口后连续无声多久才算说完（默认 2.0s）")
    p.add_argument("--entity-silence", type=float, default=3.0,
                   help="句尾像数字/邮箱/地址时，静音放宽到这个上限（默认 3.0s）")
    p.add_argument("--no-entity-hold", action="store_false", dest="entity_hold", default=True,
                   help="关掉句尾实体保护")
    p.add_argument("--eot-model", choices=["none", "voxturn"], default="none",
                   help="语义端点模型：静音 --eot-pause 秒后由模型判断是否说完，--min-silence 变成兜底的上限。"
                        "默认 none，只按静音时长判断")
    p.add_argument("--eot-pause", type=float, default=0.2, help="静音多久后开始问端点模型（默认 0.2s）")
    p.add_argument("--eot-recheck", type=float, default=0.25, help="模型说「没说完」时，隔多久再问一次（默认 0.25s）")
    p.add_argument("--eot-threshold", type=float, default=0.8, help="「说完了」的概率达到多少就判说完（默认 0.8）")
    p.add_argument("--eot-fast", action=argparse.BooleanOptionalAction, default=True,
                   help="VoxTurn 服务模式：合并 LoRA + CUDA Graph（默认开；精确评测可关）")
    p.add_argument("--eot-device", choices=["cuda", "cpu"], default="cuda",
                   help="VoxTurn 推理设备（默认 cuda）")
    p.add_argument("--eot-model-dir", default="voxturn",
                   help="相对 --models-dir 的 VoxTurn 权重目录（默认 voxturn）")
    p.add_argument("--eot-backbone-dir", default="qwen3-asr-0.6b-hf",
                   help="相对 --models-dir 的 Qwen3-ASR-0.6B 目录（默认 qwen3-asr-0.6b-hf）")
    p.add_argument("--first-max", type=int, help="切句器：首句最长多少字（英语按词计；默认中文 24、英语 16）")
    p.add_argument("--soft-min", type=int, help="切句器：首句在逗号前至少多少字才切（英语按词计；默认 2）")
    if cfg is not None:
        p.set_defaults(first_max=cfg.splitter.first_max, soft_min=cfg.splitter.soft_min)
    add_asr2_args(p, cfg=cfg)
    p.add_argument("--guard-min-speech", type=float, default=0.2, help="防自打断·防抖：播放中连续有声多久才算插话（默认 0.2s）")
    p.add_argument("--guard-threshold", type=float, default=0.5, help="防自打断·阈值：播放中 VAD 的阈值（默认 0.5，和平常一样）")
    p.add_argument("--guard-db", type=float, default=-35.0, help="防自打断·能量门槛：播放中低于这个 dBFS 不算语音")
    p.add_argument("--no-energy", action="store_true", help="关掉能量门槛这一层")
    p.add_argument("--no-threshold", action="store_true", help="关掉阈值这一层")
    if cfg is not None:
        p.set_defaults(
            vad=cfg.endpoint.vad,
            threshold=cfg.endpoint.vad_threshold,
            min_speech=cfg.endpoint.min_speech,
            min_silence=cfg.endpoint.min_silence,
            entity_silence=cfg.endpoint.entity_silence,
            entity_hold=cfg.endpoint.entity_hold,
            eot_model=cfg.eot.model,
            eot_pause=cfg.eot.pause_sec,
            eot_recheck=cfg.eot.recheck_sec,
            eot_threshold=cfg.eot.threshold,
            eot_fast=cfg.eot.fast,
            eot_device=cfg.eot.device,
            eot_model_dir=cfg.eot.model_dir,
            eot_backbone_dir=cfg.eot.backbone_dir,
            guard_min_speech=cfg.guard.min_speech,
            guard_threshold=cfg.guard.threshold,
            guard_db=cfg.guard.db,
        )


def add_eval_asr_parser(sub, cfg: RawpipeConfig | None = None) -> None:
    p = sub.add_parser("eval-asr", help="ASR 评测集：中文算 CER、英语算 WER（可同时跑二次识别）")
    p.add_argument("--set", dest="set", required=True,
                   help="数据集目录，里面要有 manifest.json（每项 file + text，file 相对该目录）")
    p.add_argument("--out", default="runs/asr", help="输出目录")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0 = 全部）")
    p.add_argument("--errors", type=int, default=0,
                   help="打印错误最多的 N 条（0 = 不打印；有二次识别时按二次识别的结果排序）")
    add_asr2_args(p, default="none", cfg=cfg)
    p.set_defaults(fn=cmd_eval_asr)


def add_w2_parsers(sub, cfg: RawpipeConfig | None = None) -> None:
    p = sub.add_parser("session", help="连续会话：VAD 端点 + 打断（W2）")
    p.add_argument("wav", help="输入 WAV，里面有几句话、中间有静音")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, default=False, help="识别、大模型、合成用假服务")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    add_session_args(p, cfg=cfg)
    p.set_defaults(fn=cmd_session)

    p = sub.add_parser("serve", help="浏览器实时对话：WebSocket（一条连接 = 一次会话）")
    p.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，只允许本机 / 隧道访问）")
    p.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, default=False,
                   help="识别、大模型、合成用假服务（不加载模型，用来试通道）")
    add_session_args(p, cfg=cfg)
    if cfg is not None:
        p.set_defaults(host=cfg.server.host, port=cfg.server.port, out=cfg.server.out)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("make-endpoint-set", help="生成端点测试集（30 句合成音 + 静音）")
    p.add_argument("--out", default="data/endpoint", help="输出目录")
    p.set_defaults(fn=cmd_make_endpoint_set)

    p = sub.add_parser("make-bargein-set", help="生成打断测试集（10 例）")
    p.add_argument("--out", default="data/bargein", help="输出目录")
    p.set_defaults(fn=cmd_make_bargein_set)

    p = sub.add_parser("eval-sweep", help="离线扫参：min_silence × 阈值（不加载大模型）")
    p.add_argument("--config", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    p.add_argument("--set", dest="set", default="data/endpoint", help="端点集目录")
    p.add_argument("--out", default="runs", help="输出目录")
    p.add_argument("--silences", default="0.3,0.5,0.6,0.7,0.8", help="要试的 min_silence，逗号分隔")
    p.add_argument("--thresholds", default="0.4,0.5,0.6", help="要试的阈值，逗号分隔")
    p.set_defaults(fn=cmd_eval_sweep)

    p = sub.add_parser("eval-endpoint", help="端点集跑数：截断率、误断率、端点延迟")
    p.add_argument("--set", dest="set", default="data/endpoint", help="端点集目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--fake", action=argparse.BooleanOptionalAction, default=False, help="识别、大模型、合成用假服务（假的合成不发声，回声测不了）")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    add_session_args(p, cfg=cfg)
    p.set_defaults(fn=cmd_eval_endpoint)

    p = sub.add_parser("eval-bargein", help="打断集跑数：10 次主动打断")
    p.add_argument("--set", dest="set", default="data/bargein", help="打断集目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--cases", default="", help="只跑哪几例，比如 '1,3,5'；默认全部")
    p.add_argument("--short-replies", action="store_true", help="用平时的提示词（回答不超过两句话）。默认用长回答，否则回答在插话之前就播完了")
    p.add_argument("--echo-db", default="-30", help="回声衰减，单位 dB；off 表示不放回声（默认 -30）")
    add_session_args(p, cfg=cfg)
    p.set_defaults(fn=cmd_eval_bargein)

    p = sub.add_parser("eval-echo", help="回声对照组：会不会自己打断自己")
    p.add_argument("--set", dest="set", default="data/bargein", help="取第一句提问用的目录")
    p.add_argument("--out", default="runs/w2", help="输出目录")
    p.add_argument("--db", default="-60,-54,-48,-42,-36,-30,-24,-18,-12,-6,0", help="要试的回声衰减，逗号分隔")
    p.add_argument("--layers", action="store_true", help="改成把关口的几层逐个关掉（回声大小用 --echo-db）")
    p.add_argument("--echo-db", default="-30", help="--layers 时的回声衰减，单位 dB（默认 -30）")
    p.add_argument("--short-replies", action="store_true", help="用平时的提示词（回答不超过两句话）。默认用长回答，回声暴露得更久")
    add_session_args(p, cfg=cfg)
    p.set_defaults(fn=cmd_eval_echo)
