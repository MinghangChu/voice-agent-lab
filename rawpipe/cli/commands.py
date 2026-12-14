"""命令的实现：会话、服务、评测。命令行参数怎么合并也在这里。"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from ..audio.format import read_wav_16k_mono, write_wav
from ..audio.sim import SimMic
from ..audio.sinks import FileSink
from ..core import model_dirs
from ..core.config import EOTPolicy, RawpipeConfig, ServerConfig, ServicesConfig, SessionConfig
from ..core.tracing import TraceEvent, TraceWriter, format_session_table, render_table
from ..dialog.session import run_session
from ..evals import asr as asr_evals
from ..evals import kb as kb_evals
from ..evals import session as session_evals
from ..evals import tools as tool_evals
from ..evals.common import save_json
from ..server import websocket as server
from ..services.factory import (
    DEFAULT_MODELS_DIR,
    Services,
    build_agent,
    build_llm,
    build_services,
    build_stt,
    build_tts,
    build_two_pass,
    require_models,
    resolve_tts_backend,
)
from ..services.tts import KOKORO_TORCH_MODEL, default_speaker_for
from . import checks
from .report import asr_summary, asr_table, case_line, case_row


def services_config(args: argparse.Namespace, cfg: RawpipeConfig | None) -> ServicesConfig:
    """服务的构造参数：命令行显式给出的优先于 YAML，YAML 优先于默认值。

    命令行参数的名字和 ServicesConfig 的字段名相同，没给出时值为 None。
    模型根目录还可以用环境变量 RAWPIPE_MODELS_DIR 指定。
    """
    values = cfg.services_overrides() if cfg is not None else {}
    if "fake" not in vars(args):           # 这个命令不支持假服务，YAML 里的 fake 对它不生效
        values.pop("fake", None)
    given = {name: value for name, value in vars(args).items()
             if name in ServicesConfig.model_fields and value is not None}
    if "profile" not in values and (fallback := getattr(args, "profile_eval", None)):
        values["profile"] = fallback         # eval-tools / eval-rag 默认跑售后助手；--profile 和 YAML 优先
    root = given.get("models_root") or values.get("models_root") or os.environ.get("RAWPIPE_MODELS_DIR") or DEFAULT_MODELS_DIR
    return ServicesConfig.model_validate({**values, **given, "models_root": Path(root)})



def cmd_check(args: argparse.Namespace) -> None:
    config = services_config(args, args.cfg)
    if args.what == "tts":
        asyncio.run(checks.check_tts(build_tts(config), Path(args.out)))
    elif args.what == "asr":
        asyncio.run(checks.check_asr(build_stt(config), Path(args.questions), realtime=not args.no_realtime,
                                     stt2=build_two_pass(config)))
    elif args.what == "vad":
        wavs = sorted(Path(args.questions).glob("*.wav"))
        if not wavs:
            sys.exit(f"{args.questions} 下没有 WAV 文件")
        checks.check_vad(config.models_root, wavs)
    else:
        asyncio.run(checks.check_llm(build_llm(config)))


def cmd_make_questions(args: argparse.Namespace) -> None:
    config = services_config(args, args.cfg)
    if config.speaker is None:
        # 已有 W1 测试音频是按 v1.0 音色生成的：v1.0 可用时继续用它，避免测试集随实现变化；
        # 只下了 v1.1-zh 的新环境则用 v1.1 的默认音色，不要白白退回 sherpa
        v10_ok = (config.models_root / model_dirs.TTS_TORCH / KOKORO_TORCH_MODEL).is_file()
        speaker = default_speaker_for(config.lang, v11_zh=not (resolve_tts_backend(config) != "torch" or v10_ok))
        config = config.model_copy(update={"speaker": speaker})
    checks.make_questions(build_tts(config), Path(args.out))


# ==================================================================== W2：端点检测与打断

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
    setup, services, config = session_setup(args)
    out = out_dir(args.out, "session")
    mic = SimMic(read_wav_16k_mono(args.wav), echo_db=parse_db(args.echo_db))
    sink = FileSink(out / "reply.wav", services.tts.sample_rate, realtime=True, on_play=mic.heard)
    t0 = time.perf_counter()
    print(f"VAD={setup.vad}  min_silence={config.min_silence_sec}s  回声={args.echo_db}dB  "
          f"{model_labels(setup, services, config.eot_policy)}  输出：{out}", flush=True)

    records = asyncio.run(run_session(mic, sink, services, config, on_event=live_printer(t0)))
    writer = TraceWriter(out / "trace.jsonl")
    for r in records:
        writer.write(r)
    writer.close()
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
        if not r.text.get("interrupted") and TraceEvent.PLAY_LAST in r.events:
            print(f"          回复 {r.text.get('reply_raw', '')!r}")
    print(f"\n日志、回复音频、麦克风听到的音频：{out}\n")
    print(format_session_table([r.to_dict() for r in records]))


def cmd_serve(args: argparse.Namespace) -> None:
    """浏览器实时对话：麦克风和扬声器在自己电脑上，模型在服务器上。"""
    _, services, config = session_setup(args)
    host, port, out = serve_address(args, args.cfg)
    try:
        asyncio.run(server.serve_forever(host, port, services, config, out=out,
                                         on_event=live_printer(time.perf_counter())))
    except KeyboardInterrupt:
        print("\n已停止")


def cmd_make_endpoint_set(args: argparse.Namespace) -> None:
    root = services_config(args, args.cfg).models_root
    require_models(root, model_dirs.TTS_SHERPA, model_dirs.VAD)
    ds = session_evals.make_endpoint_set(root, Path(args.out))
    n_pause = sum(1 for u in ds["utterances"] if u["has_pause"])
    print(f"{len(ds['utterances'])} 句，其中 {n_pause} 句带句中停顿；整段 {ds['seconds']:.0f}s，"
          f"oracle 检出 {len(ds['speech'])} 段语音 -> {args.out}")


def cmd_make_bargein_set(args: argparse.Namespace) -> None:
    root = services_config(args, args.cfg).models_root
    require_models(root, model_dirs.TTS_SHERPA)
    cases = session_evals.make_bargein_set(root, Path(args.out))
    print(f"{len(cases)} 例 -> {args.out}")
    for c in cases:
        print(f"  {c['id']:2d}  播出 {c['offset']}s 后插话：{c['interrupt']}")


def cmd_eval_sweep(args: argparse.Namespace) -> None:
    """离线扫参，不加载识别、大模型、合成，几秒钟跑完。"""
    root = services_config(args, args.cfg).models_root
    require_models(root, model_dirs.VAD)
    set_dir = Path(args.set)
    ds = session_evals.load_endpoint_set(set_dir)
    pcm = read_wav_16k_mono(set_dir / "session.wav")
    rows = session_evals.sweep_endpoint(pcm, root / model_dirs.VAD / "model.onnx", ds,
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
    save_json(out / "sweep.json", rows)
    print(f"结果：{out / 'sweep.json'}")


def cmd_eval_endpoint(args: argparse.Namespace) -> None:
    setup, services, config = session_setup(args)
    out = out_dir(args.out, "endpoint")
    print(f"min_silence={config.min_silence_sec}s  阈值={setup.vad_threshold}  回声={args.echo_db}dB  "
          f"{model_labels(setup, services, config.eot_policy)}  输出：{out}", flush=True)
    score = asyncio.run(session_evals.eval_endpoint(
        services, config, Path(args.set), out, echo_db=parse_db(args.echo_db)))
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
    _, services, config = session_setup(args)
    out = out_dir(args.out, "bargein")
    cases = session_evals.load_bargein_set(Path(args.set))
    ids = [int(x) for x in args.cases.split(",")] if args.cases else [c["id"] for c in cases]
    print(f"回声={args.echo_db}dB  输出：{out}", flush=True)
    results = []
    for case in cases:
        if case["id"] not in ids:
            continue
        r = asyncio.run(session_evals.run_bargein_case(
            services, config, case, Path(args.set), out, echo_db=parse_db(args.echo_db)))
        results.append(r)
        print(f"  {r['id']:2d}  播出 {r['offset']}s 后插话：" + case_line(r), flush=True)
    save_json(out / "bargein.json", results)
    print()
    row_fmt = "%-4s %-7s %-8s %-8s %-7s %-7s %-8s %-8s %-5s %s"
    print(row_fmt % ("例", "播出s", "判开口", "停播", "清掉s", "字错率", "LLM停", "TTS停", "成功", "说明"))
    for r in results:
        print(row_fmt % case_row(r))
    print("\n判开口 / 停播 / LLM停 / TTS停 的单位是 ms，从插话进入麦克风的那一刻起算；"
          "成功要同时满足：停播 ≤500ms、新回复播出的帧数等于产出的帧数、字错误率 ≤20%、新回复播完")
    n_ok = sum(1 for r in results if r["success"])
    print(f"\n主动打断成功 {n_ok}/{len(results)}")
    print(f"结果：{out / 'bargein.json'}")


def cmd_eval_echo(args: argparse.Namespace) -> None:
    """对照组：只放回声、不插话。--layers 把关口的几层逐个关掉，看各层的作用。"""
    asyncio.run(_echo_main(args))


async def _echo_main(args: argparse.Namespace) -> None:
    _, services, config = session_setup(args)
    set_dir = Path(args.set)
    question = read_wav_16k_mono(set_dir / session_evals.load_bargein_set(set_dir)[0]["question_file"])

    async def run_all(runs: list[tuple[str, float | None, SessionConfig]], out: Path) -> list[dict]:
        results = []
        for label, echo_db, run_config in runs:
            r = await session_evals.run_echo_control(services, run_config, question, out, echo_db=echo_db)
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
        def without(**layers) -> SessionConfig:
            return config.model_copy(update={"guard": config.guard.model_copy(update=layers)})

        runs = [("关口都开", db, config),
                ("关掉能量门槛", db, without(min_dbfs=None)),
                ("关掉防抖", db, without(min_speech_sec=0.12)),
                ("关掉尾音把关", db, without(tail_sec=0.0)),
                ("全部关掉", db, without(min_speech_sec=0.12, vad_threshold=None, min_dbfs=None, tail_sec=0.0))]
        print(f"回声 {args.echo_db}dB，逐层关闭。输出：{out}", flush=True)
        results += await run_all(runs, out)
    else:
        dbs = [parse_db(x) for x in args.db.split(",")]
        print(f"回声衰减从 {dbs[0]}dB 到 {dbs[-1]}dB。输出：{out}", flush=True)
        results += await run_all([(f"回声 {db}dB", db, config) for db in dbs], out)
    bad = [r for r in results if r["self_interrupted"]]
    print(f"\n自打断 {len(bad)}/{len(results)} 次" + ("" if not bad else "：" + "、".join(r["label"] for r in bad)))
    print(f"结果：{out / 'echo.json'}")
    save_json(out / "echo.json", results)


def cmd_eval_asr(args: argparse.Namespace) -> None:
    """ASR 评测集：逐条识别，中文算 CER、英语算 WER；可选同时跑二次识别。"""
    set_dir = Path(args.set)
    if not (set_dir / "manifest.json").is_file():
        sys.exit(f"{set_dir} 下没有 manifest.json（每项至少要有 file 和 text）")
    setup = services_config(args, args.cfg)
    stt, stt2 = build_stt(setup), build_two_pass(setup)
    out = out_dir(args.out, "asr")
    lang = setup.lang
    metric_label = "词错误率" if lang == "en" else "字错误率"
    print(f"数据集={set_dir}  语言={lang}  指标={metric_label}  "
          f"二次识别={setup.asr_two_pass}  输出：{out}", flush=True)
    result = asyncio.run(asr_evals.eval_asr_set(stt, set_dir, out, stt2=stt2, lang=lang,
                                            limit=args.limit, stt_name=model_dirs.ASR[lang]))
    print()
    print(asr_table(result, metric_label))
    print()
    print(asr_summary(result, metric_label))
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



def session_config(args: argparse.Namespace, cfg: RawpipeConfig | None, lang: str) -> SessionConfig:
    """会话参数：把命令行和 YAML 合并。命令行显式给出的优先于 YAML，YAML 优先于默认值。"""
    guard = {}
    if args.guard_min_speech is not None:
        guard["min_speech_sec"] = args.guard_min_speech
    if args.no_threshold:
        guard["vad_threshold"] = None
    elif args.guard_threshold is not None:
        guard["vad_threshold"] = args.guard_threshold
    if args.no_energy:
        guard["min_dbfs"] = None
    elif args.guard_db is not None:
        guard["min_dbfs"] = args.guard_db
    if args.guard_tail is not None:
        guard["tail_sec"] = args.guard_tail
    cli = {
        "lang": lang,
        "min_speech_sec": args.min_speech_sec, "min_silence_sec": args.min_silence_sec,
        "max_utterance_sec": args.max_utterance_sec, "preroll_sec": args.preroll_sec,
        "entity_hold": args.entity_hold, "entity_silence_sec": args.entity_silence_sec,
        "guard": guard,
        "eot_policy": _given({"pause_sec": args.eot_pause, "recheck_sec": args.eot_recheck,
                              "threshold": args.eot_threshold}),
        "splitter": _given({"first_max": args.first_max, "soft_min": args.soft_min}),
    }
    values = cfg.session_overrides() if cfg is not None else {}
    for key, value in cli.items():
        if isinstance(value, dict):
            values.setdefault(key, {}).update(value)
        elif value is not None:
            values[key] = value
    return SessionConfig.model_validate(values)


def _given(options: dict) -> dict:
    """命令行里给出了值的项。没给的不出现在结果里，好让 YAML 的值生效。"""
    return {key: value for key, value in options.items() if value is not None}


def serve_address(args: argparse.Namespace, cfg: RawpipeConfig | None) -> tuple[str, int, str]:
    """serve 的监听地址和输出目录：命令行给了就用命令行的，否则用 YAML 里的，默认值见 ServerConfig。"""
    saved = cfg.server if cfg is not None else ServerConfig()
    return (args.host if args.host is not None else saved.host,
            args.port if args.port is not None else saved.port,
            args.out if args.out is not None else saved.out)


def session_setup(args: argparse.Namespace) -> tuple[ServicesConfig, Services, SessionConfig]:
    """会话类命令共用的准备步骤：合并两份参数，建好全部服务。"""
    setup = services_config(args, args.cfg)
    return setup, build_services(setup), session_config(args, args.cfg, setup.lang)


def model_labels(setup: ServicesConfig, services: Services, policy: EOTPolicy) -> str:
    """日志里写当前实际用上的可选模型。假服务模式下它们都没有加载。"""
    eot = setup.eot_model if services.eot is not None else "none"
    two_pass = setup.asr_two_pass if services.two_pass is not None else "none"
    if eot != "none":
        eot += f"（静音 {policy.pause_sec}s 后开始判断，阈值 {policy.threshold}）"
    return f"端点模型={eot}  二次识别={two_pass}"




def cmd_eval_tools(args: argparse.Namespace) -> None:
    """工具调用评测：问题以文本直接交给售后助手，检查该调的工具都调了、参数都对。"""
    setup = services_config(args, args.cfg)
    cases = json.loads((Path(args.set) / "tools_set.json").read_text(encoding="utf-8"))
    agent = build_agent(setup, build_llm(setup))
    out = out_dir(args.out, "tools")
    print(f"场景={setup.profile}  评测集={args.set}  输出：{out}", flush=True)
    results = tool_evals.run_tools(agent, cases)
    for r in results:
        rejected = f"  拦下 {r['rejected']} 次没有依据的调用" if r["rejected"] else ""
        print(f"  {r['id']:<10s} {'通过' if r['ok'] else '失败'}  {'；'.join(r['problems'])}{rejected}", flush=True)
    print()
    header = ["例", "说了什么", "调用的工具", "回复"]
    rows = [[r["id"], " / ".join(r["turns"]),
             "、".join(f"{c['name']}({c['arguments']})" + ("（已拦下）" if c["rejected"] else "")
                       for c in r["calls"]) or "不调用",
             " / ".join(r["replies"])] for r in results]
    print(render_table(header, rows))
    n_ok = sum(1 for r in results if r["ok"])
    n_rejected = sum(r["rejected"] for r in results)
    print(f"\n通过 {n_ok}/{len(results)}；拦下 {n_rejected} 次没有依据的调用")
    save_json(out / "tools.json", results)
    print(f"结果：{out / 'tools.json'}")


def cmd_eval_rag(args: argparse.Namespace) -> None:
    """知识问答评测：20 道范围内看召回和答案，5 道范围外看有没有如实说不知道。"""
    setup = services_config(args, args.cfg)
    cases = json.loads((Path(args.set) / "questions.json").read_text(encoding="utf-8"))
    agent = build_agent(setup, build_llm(setup))
    out = out_dir(args.out, "rag")
    print(f"评测集={args.set}  输出：{out}", flush=True)
    result = asyncio.run(kb_evals.eval_rag(agent, cases))
    for r in result["in_scope"]:
        mark = "好" if r["on_topic"] else "答非所问"
        recall = "召回" if r["recalled"] else "没召回"
        print(f"  {r['id']}  {recall}  {mark}  取回 {','.join(r['hits'])}  问：{r['question']}", flush=True)
    for r in result["out_of_scope"]:
        mark = "如实说不知道" if r["refused"] else "编造"
        print(f"  {r['id']}  {mark}  问：{r['question']}", flush=True)
    print()
    print(f"范围内 {result['n']} 题：检索召回 {result['recall']}/{result['n']}，"
          f"答非所问 {result['off_topic']}/{result['n']}（{result['off_topic_rate']:.0%}）")
    print(f"范围外 {result['n_out']} 题：编造 {result['fabricated']}/{result['n_out']}")
    save_json(out / "rag.json", result)
    print(f"结果：{out / 'rag.json'}")
