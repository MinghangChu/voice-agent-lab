"""命令的实现：会话、服务、评测。命令行参数怎么合并也在这里。"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from ..audio.format import SAMPLE_RATE, read_wav_16k_mono, write_wav
from ..audio.sim import SimMic
from ..audio.sinks import FileSink
from ..companion.extract import MemoryExtractor
from ..companion.models import SessionInfo
from ..companion.persona import PersonaCatalog, PersonaError
from ..companion.service import CompanionBackend
from ..companion.store import MemoryStore, MemoryStoreError
from ..core import model_dirs
from ..core.config import DUPLEX_ROUTES, EOTPolicy, RawpipeConfig, ServerConfig, ServicesConfig, SessionConfig
from ..core.tracing import (
    EndReason,
    SessionRecord,
    TraceEvent,
    TraceWriter,
    format_session_table,
    render_table,
    system_info,
    write_session_record,
)
from ..dialog.conversation import Conversation
from ..dialog.duplex_session import run_duplex_session
from ..dialog.prompts import system_prompt
from ..dialog.session import run_session
from ..evals import asr as asr_evals
from ..evals import companion as companion_evals
from ..evals import duplex as duplex_evals
from ..evals import emotion as emotion_evals
from ..evals import kb as kb_evals
from ..evals import session as session_evals
from ..evals import tools as tool_evals
from ..evals.common import save_json
from ..server import websocket as server
from ..services.factory import (
    DEFAULT_MODELS_DIR,
    DuplexServices,
    Services,
    build_agent,
    build_duplex_services,
    build_embedder,
    build_emotion_model,
    build_llm,
    build_services,
    build_stt,
    build_tts,
    build_two_pass,
    open_prompt_source,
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
    companion = dict(values.get("companion", {}))
    emotion = dict(companion.get("emotion", {}))
    speech_emotion = dict(companion.get("speech_emotion", {}))
    if (persona := getattr(args, "persona", None)) is not None:
        companion["persona"] = persona
    if (memory_db := getattr(args, "memory_db", None)) is not None:
        companion["db"] = memory_db
    if (emotion_model := getattr(args, "emotion_model", None)) is not None:
        emotion["model"] = emotion_model
    if (speech_emotion_model := getattr(args, "speech_emotion_model", None)) is not None:
        speech_emotion["model"] = speech_emotion_model
    if emotion:
        companion["emotion"] = emotion
    if speech_emotion:
        companion["speech_emotion"] = speech_emotion
    if companion:
        values["companion"] = companion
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
        asyncio.run(checks.check_llm(build_llm(config),
                                     system_prompt(config.lang, config.long_replies, config.profile)))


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

DUPLEX_REPLAY_TAIL_SEC = 30.0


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


def config_snapshot(setup: ServicesConfig, config: SessionConfig) -> dict:
    """会话目录里 session.json 的配置快照：实际生效的两层参数。"""
    return {"session": config.model_dump(mode="json"), "services": setup.model_dump(mode="json")}


def cmd_session(args: argparse.Namespace) -> None:
    """连续会话：输入一个长 WAV（里面有几句话，中间有静音），输出每一轮的日志和耗时表。"""
    setup = services_config(args, args.cfg)
    config = session_config(args, args.cfg, setup.lang)
    out = out_dir(args.out, "session")
    echo_db = parse_db(args.echo_db)
    wav_pcm = read_wav_16k_mono(args.wav)
    mic = SimMic(wav_pcm, echo_db=echo_db)
    services = build_session_services(setup)
    sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)
    t0 = time.perf_counter()
    started_dt = datetime.now()
    started_at = started_dt.isoformat(timespec="seconds")
    echo = "不放回声" if echo_db is None else f"{echo_db:g}dB"

    if isinstance(services, DuplexServices):
        print(f"路线={setup.route}  模型=EdgeIn-Omni-2B-INT8  回声={echo}  输出：{out}", flush=True)
        try:
            records = asyncio.run(run_duplex_session(mic, sink, services, config))
        except Exception as exc:
            write_session_record(out, SessionRecord(
                session_id=out.name, started_at=started_at,
                ended_at=datetime.now().isoformat(timespec="seconds"),
                duration_sec=time.perf_counter() - t0, end_reason=EndReason.ERROR, turns=0,
                config=config_snapshot(setup, config), system=system_info(),
                error=f"{type(exc).__name__}: {exc}"))
            raise
        finally:
            services.close()
        writer = TraceWriter(out / "trace.jsonl")
        for record in records:
            writer.write(record)
        writer.close()
        write_wav(out / "mic.wav", mic.heard_pcm)
        write_session_record(out, SessionRecord(
            session_id=out.name, started_at=started_at,
            ended_at=datetime.now().isoformat(timespec="seconds"),
            duration_sec=time.perf_counter() - t0, end_reason=EndReason.CAPTURE_EOF,
            turns=len(records), config=config_snapshot(setup, config), system=system_info()))
        print()
        for record in records:
            line = f"第 {record.turn_id} 轮：回复 {record.text.get('reply_raw', '')!r}"
            if record.text.get("interrupted"):
                info = record.text.get("interrupt", {})
                line += f"  【被打断】播出去 {info.get('played_sec', 0)}s，清掉 {info.get('dropped_sec', 0)}s"
            print(line)
        print(f"\n日志、回复音频、麦克风听到的音频：{out}\n")
        print(format_session_table([r.to_dict() for r in records]))
        return

    print(f"VAD={setup.vad}  min_silence={config.min_silence_sec}s  回声={echo}  "
          f"{model_labels(setup, services, config.eot_policy)}  输出：{out}", flush=True)

    if services.cascade is not None:
        prompt_source, companion = open_prompt_source(services, args.user)
    else:
        prompt_source, companion = None, None
    if companion is not None and setup.speaker is None and companion.persona.voice.speaker:
        assert services.cascade is not None
        services.cascade.tts.set_speaker(companion.persona.voice.speaker)
    conversation = Conversation()

    async def main():
        try:
            return await run_session(mic, sink, services, config, prompt_source=prompt_source,
                                     conversation=conversation, on_event=live_printer(t0))
        finally:
            if companion is not None:
                report = await companion.finish(conversation, SessionInfo(
                    session_id=out.name, user_id=args.user, started_at=started_dt,
                    ended_at=datetime.now(), turns=len(conversation.turns)))
                detail = f"，{report.memories} 条" if report.memories else ""
                error = f"，{report.error}" if report.error else ""
                print(f"[记忆] {report.status}{detail}，{report.ms:.0f}ms{error}", flush=True)

    records = asyncio.run(main())
    writer = TraceWriter(out / "trace.jsonl")
    for r in records:
        writer.write(r)
    writer.close()
    write_wav(out / "mic.wav", mic.heard_pcm)          # 麦克风实际听到的（用户声 + 回声）
    write_session_record(out, SessionRecord(
        session_id=out.name,
        started_at=started_at,
        ended_at=datetime.now().isoformat(timespec="seconds"),
        duration_sec=time.perf_counter() - t0,
        end_reason=EndReason.CAPTURE_EOF,
        turns=len(records),
        config=config_snapshot(setup, config),
        system=system_info(),
        user_id=args.user if companion is not None else None,
        persona_id=companion.persona.id if companion is not None else None,
    ))

    print()
    for r in records:
        if r.text.get("proactive"):
            line = f"第 {r.turn_id} 轮：主动开场"
        elif "asr_text" in r.text:
            line = f"第 {r.turn_id} 轮：识别 {r.text['asr_text']!r}"
        else:
            line = f"第 {r.turn_id} 轮：语音输入"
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


def cmd_replay(args: argparse.Namespace) -> None:
    """录音回放：把用户侧 WAV 逐个喂给连续会话，每个输入写一个完整的会话目录。

    输入是助手麦克风收到的声音，不放回声；和 `session` 一样按实时速度播放，延迟指标才有意义。
    """
    setup = services_config(args, args.cfg)
    config = session_config(args, args.cfg, setup.lang)
    echo_db = parse_db(args.echo_db)
    echo = "不放回声" if echo_db is None else f"{echo_db:g}dB"
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    wavs: list[Path] = []
    for raw in args.wav:
        path = Path(raw)
        if path.is_dir():
            wavs.extend(sorted(path.glob("*.wav")))
        elif path.is_file() and path.suffix.lower() == ".wav":
            wavs.append(path)
        else:
            sys.exit(f"不是 WAV 文件或目录：{path}")
    if not wavs:
        sys.exit("没有找到 WAV 文件")
    names = [wav.stem for wav in wavs]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        sys.exit(f"文件名重复，无法确定输出目录：{'、'.join(duplicated)}")
    services = build_session_services(setup)

    if isinstance(services, DuplexServices):
        vad_label = "不用" if services.vad is None else str(setup.vad)
        print(f"路线={setup.route}  模型=EdgeIn-Omni-2B-INT8  VAD={vad_label}  回声={echo}  "
              f"输入 {len(wavs)} 个 WAV -> {root}", flush=True)
        try:
            for wav in wavs:
                out = root / wav.stem
                if not args.force and (out / "trace.jsonl").is_file():
                    print(f"跳过 {wav.name}（已有轨迹）", flush=True)
                    continue
                out.mkdir(parents=True, exist_ok=True)
                (out / "trace.jsonl").unlink(missing_ok=True)
                wav_pcm = read_wav_16k_mono(wav)
                audio_sec = len(wav_pcm) / (2 * SAMPLE_RATE)
                mic = SimMic(wav_pcm, total_sec=audio_sec + DUPLEX_REPLAY_TAIL_SEC, echo_db=echo_db)
                sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True,
                                on_play=mic.heard)

                def stop_after_reply(kind, trace, _mic=mic):
                    if kind in ("play_done", "no_reply"):
                        _mic.stopped = True

                t0 = time.perf_counter()
                started_at = datetime.now().isoformat(timespec="seconds")
                try:
                    records = asyncio.run(run_duplex_session(
                        mic, sink, services, config, on_event=stop_after_reply))
                except Exception as exc:
                    write_session_record(out, SessionRecord(
                        session_id=out.name, started_at=started_at,
                        ended_at=datetime.now().isoformat(timespec="seconds"),
                        duration_sec=time.perf_counter() - t0, end_reason=EndReason.ERROR, turns=0,
                        config=config_snapshot(setup, config), system=system_info(),
                        error=f"{type(exc).__name__}: {exc}"))
                    raise
                writer = TraceWriter(out / "trace.jsonl")
                for record in records:
                    writer.write(record)
                writer.close()
                write_wav(out / "mic.wav", mic.heard_pcm)
                write_session_record(out, SessionRecord(
                    session_id=out.name,
                    started_at=started_at,
                    ended_at=datetime.now().isoformat(timespec="seconds"),
                    duration_sec=time.perf_counter() - t0,
                    end_reason=EndReason.CAPTURE_EOF,
                    turns=len(records),
                    config=config_snapshot(setup, config),
                    system=system_info(),
                ))
                print(f"{wav.name}：{len(records)} 轮 -> {out}", flush=True)
        finally:
            services.close()
        return

    cascade = services.cascade
    if cascade is not None and cascade.companion is not None:
        sys.exit("replay 不写记忆；陪伴场景请用 session 或 serve")
    prompt_source = cascade.require_prompt_source() if cascade is not None else None
    print(f"VAD={setup.vad}  min_silence={config.min_silence_sec}s  回声={echo}  "
          f"{model_labels(setup, services, config.eot_policy)}  输入 {len(wavs)} 个 WAV -> {root}", flush=True)

    for wav in wavs:
        out = root / wav.stem
        if not args.force and (out / "trace.jsonl").is_file():
            print(f"跳过 {wav.name}（已有轨迹）", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "trace.jsonl").unlink(missing_ok=True)
        mic = SimMic(read_wav_16k_mono(wav), echo_db=echo_db)
        sink = FileSink(out / "reply.wav", services.engine.sample_rate, realtime=True, on_play=mic.heard)
        t0 = time.perf_counter()
        started_at = datetime.now().isoformat(timespec="seconds")
        records = asyncio.run(run_session(mic, sink, services, config, prompt_source=prompt_source))
        writer = TraceWriter(out / "trace.jsonl")
        for record in records:
            writer.write(record)
        writer.close()
        write_wav(out / "mic.wav", mic.heard_pcm)
        write_session_record(out, SessionRecord(
            session_id=out.name,
            started_at=started_at,
            ended_at=datetime.now().isoformat(timespec="seconds"),
            duration_sec=time.perf_counter() - t0,
            end_reason=EndReason.CAPTURE_EOF,
            turns=len(records),
            config=config_snapshot(setup, config),
            system=system_info(),
        ))
        print(f"{wav.name}：{len(records)} 轮 -> {out}", flush=True)


def cmd_memory(args: argparse.Namespace) -> None:
    """查看或删除陪伴记忆。直接操作记忆库，不加载识别/生成/合成模型。"""
    setup = services_config(args, args.cfg)
    embedder = build_embedder(setup, setup.companion.embedding_model)
    if args.action == "reindex":
        count = MemoryStore.reindex(Path(setup.companion.db), embedder)
        print(f"已重建 {count} 条记忆的向量")
        return
    store = MemoryStore(Path(setup.companion.db), embedder, dedupe_score=setup.companion.dedupe_score)
    try:
        if args.action == "list":
            rows = store.list_memories(args.user)
            if not rows:
                print(f"用户 {args.user} 没有记忆")
                return
            table = [[str(m.id), m.kind, "是" if m.pinned else "", m.created_at.date().isoformat(), m.text]
                     for m in rows]
            print(render_table(["id", "kind", "pinned", "日期", "内容"], table))
        elif args.action == "forget":
            if args.memory_id is None:
                sys.exit("forget 需要记忆 id：python -m rawpipe memory forget <id> --user <用户>")
            if not store.forget(args.user, args.memory_id):
                sys.exit(f"没有找到记忆 {args.memory_id}（用户 {args.user}）")
            print(f"已删除记忆 {args.memory_id}")
        else:
            if not args.yes:
                count = len(store.list_memories(args.user))
                sys.exit(f"这会删除用户 {args.user} 的 {count} 条记忆；确认请加 --yes")
            store.clear(args.user)
            print(f"已清除用户 {args.user} 的记忆")
    finally:
        store.close()



def cmd_serve(args: argparse.Namespace) -> None:
    """浏览器实时对话：麦克风和扬声器在自己电脑上，模型在服务器上。"""
    setup = services_config(args, args.cfg)
    config = session_config(args, args.cfg, setup.lang)
    host, port, out = serve_address(args, args.cfg)
    services = build_session_services(setup)
    if isinstance(services, DuplexServices):
        try:
            asyncio.run(server.serve_duplex_forever(host, port, services, config, out=out,
                                                    config_snapshot=config_snapshot(setup, config)))
        except KeyboardInterrupt:
            print("\n已停止")
        finally:
            services.close()
        return
    try:
        asyncio.run(server.serve_forever(host, port, services, config, out=out,
                                         config_snapshot=config_snapshot(setup, config),
                                         default_user=args.user,
                                         speaker_locked=setup.speaker is not None,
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
    setup = services_config(args, args.cfg)
    config = session_config(args, args.cfg, setup.lang)
    duplex = setup.route in DUPLEX_ROUTES
    services = build_session_services(setup)
    try:
        if duplex:
            out = out_dir(args.out, "bargein")
            cases = session_evals.load_bargein_set(Path(args.set))
            ids = [int(x) for x in args.cases.split(",")] if args.cases else [c["id"] for c in cases]
            print(f"路线={setup.route}  回声={args.echo_db}dB  输出：{out}", flush=True)
            results = []
            for case in cases:
                if case["id"] not in ids:
                    continue
                r = asyncio.run(duplex_evals.run_bargein_case(
                    services, config, case, Path(args.set), out, echo_db=parse_db(args.echo_db)))
                results.append(r)
                print(f"  {r['id']:2d}  播出 {r['offset']}s 后插话：" + case_line(r), flush=True)
            save_json(out / "bargein.json", results)
            print()
            row_fmt = "%-4s %-7s %-8s %-8s %-7s %-7s %-8s %-8s %-5s %s"
            print(row_fmt % ("例", "播出s", "判开口", "停播", "清掉s", "字错率", "LLM停", "TTS停", "成功", "说明"))
            for r in results:
                print(row_fmt % case_row(r))
            n_ok = sum(1 for r in results if r["success"])
            print(f"\n主动打断成功 {n_ok}/{len(results)}")
            print(f"结果：{out / 'bargein.json'}")
            return
    finally:
        if duplex:
            services.close()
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
    setup = services_config(args, args.cfg)
    if setup.route in DUPLEX_ROUTES:
        config = session_config(args, args.cfg, setup.lang)
        services = build_duplex_services(setup)
        try:
            asyncio.run(_duplex_echo_main(args, setup.route, services, config))
        finally:
            services.close()
        return
    asyncio.run(_echo_main(args))


def _echo_guard_runs(config: SessionConfig, db: float | None) -> list[tuple[str, float | None, SessionConfig]]:
    """回声对照：关口都开，以及逐层关闭的四个对照组。"""
    def without(**layers) -> SessionConfig:
        return config.model_copy(update={"guard": config.guard.model_copy(update=layers)})

    return [
        ("关口都开", db, config),
        ("关掉能量门槛", db, without(min_dbfs=None)),
        ("关掉防抖", db, without(min_speech_sec=0.12)),
        ("关掉尾音把关", db, without(tail_sec=0.0)),
        ("全部关掉", db, without(min_speech_sec=0.12, vad_threshold=None, min_dbfs=None, tail_sec=0.0)),
    ]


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
        runs = _echo_guard_runs(config, db)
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


async def _duplex_echo_main(args: argparse.Namespace, route: str, services: DuplexServices,
                             config: SessionConfig) -> None:
    set_dir = Path(args.set)
    question = read_wav_16k_mono(set_dir / session_evals.load_bargein_set(set_dir)[0]["question_file"])
    out = out_dir(args.out, "echo")
    if args.layers:
        db = parse_db(args.echo_db)
        runs = _echo_guard_runs(config, db)
        print(f"路线={route}  回声 {args.echo_db}dB，逐层关闭。输出：{out}", flush=True)
    else:
        dbs = [parse_db(x) for x in args.db.split(",")]
        runs = [(f"回声 {db}dB", db, config) for db in dbs]
        print(f"路线={route}  回声衰减从 {dbs[0]}dB 到 {dbs[-1]}dB。输出：{out}", flush=True)
    results = []
    for i, (label, db, run_config) in enumerate(runs):
        r = await duplex_evals.run_echo_control(
            services, run_config, question, out / f"echo_{i:02d}", echo_db=db)
        r["label"] = label
        results.append(r)
        print(f"  {label:<16s} 回复 {r['reply_sec']:4.1f}s  "
              f"自打断：{'是' if r['self_interrupted'] else '否'}", flush=True)
    bad = [r for r in results if r["self_interrupted"]]
    print(f"\n自打断 {len(bad)}/{len(results)} 次" + ("" if not bad else "：" + "、".join(r["label"] for r in bad)))
    save_json(out / "echo.json", results)
    print(f"结果：{out / 'echo.json'}")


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
        "history_turns": args.history_turns,
        "proactive": _given({"opener": args.proactive_opener, "backchannel": args.backchannel}),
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


def build_session_services(setup: ServicesConfig) -> Services | DuplexServices:
    return build_duplex_services(setup) if setup.route in DUPLEX_ROUTES else build_services(setup)


def prepare_session(args: argparse.Namespace) -> tuple[ServicesConfig, Services | DuplexServices, SessionConfig]:
    """按 route 建服务：全双工路线走 build_duplex_services，其余和原来一样。"""
    setup = services_config(args, args.cfg)
    config = session_config(args, args.cfg, setup.lang)
    return setup, build_session_services(setup), config


def model_labels(setup: ServicesConfig, services: Services, policy: EOTPolicy) -> str:
    """日志里写当前实际用上的路线和可选模型。假服务模式下它们都没有加载。"""
    eot = setup.eot_model if services.eot is not None else "none"
    if eot != "none":
        eot += f"（静音 {policy.pause_sec}s 后开始判断，阈值 {policy.threshold}）"
    if setup.route == "e2e-simplex":
        return f"路线=e2e-simplex  端点模型={eot}"
    cascade = services.cascade
    two_pass = setup.asr_two_pass if cascade is not None and cascade.two_pass is not None else "none"
    return f"路线=cascade  端点模型={eot}  二次识别={two_pass}"




def cmd_eval_tools(args: argparse.Namespace) -> None:
    """工具调用评测：问题以文本直接交给售后助手，检查该调的工具都调了、参数都对。"""
    setup = services_config(args, args.cfg)
    cases = json.loads((Path(args.set) / "tools_set.json").read_text(encoding="utf-8"))
    agent = build_agent(setup, build_llm(setup))
    out = out_dir(args.out, "tools")
    print(f"场景={setup.profile}  评测集={args.set}  输出：{out}", flush=True)
    results = tool_evals.run_tools(agent, cases,
                                   system_prompt=system_prompt(setup.lang, setup.long_replies, setup.profile))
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


def cmd_eval_companion(args: argparse.Namespace) -> None:
    """文本级多会话评测：记忆召回、用户隔离、人设。用临时记忆库，不碰真实用户数据。"""
    setup = services_config(args, args.cfg)
    if setup.profile != "companion":
        setup = setup.model_copy(update={"profile": "companion"})
    try:
        data = companion_evals.load_scenarios(args.set)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    out = out_dir(args.out, "companion")
    llm = build_llm(setup)
    embedder = build_embedder(setup, setup.companion.embedding_model)
    configured = (args.cfg.dialogue.history_turns
                  if args.cfg is not None and args.cfg.dialogue.history_turns is not None
                  else SessionConfig().history_turns)
    history_turns = args.history_turns if args.history_turns is not None else configured
    settings = setup.companion.model_copy(update={"db": str(out / "memory.db")})
    try:
        store = MemoryStore(Path(settings.db), embedder, dedupe_score=settings.dedupe_score)
    except MemoryStoreError as exc:
        sys.exit(str(exc))
    try:
        try:
            personas = PersonaCatalog(settings.persona_dir)
        except PersonaError as exc:
            sys.exit(str(exc))
        backend = CompanionBackend(settings, personas, store, embedder,
                                   MemoryExtractor(llm, max_chars=settings.extract_chars),
                                   build_emotion_model(setup))
        result = asyncio.run(companion_evals.run_eval(
            backend, build_agent(setup, llm), data, history_turns=history_turns, limit=args.limit))
    finally:
        store.close()
    save_json(out / "result.json", result)
    summary = result["summary"]
    print(f"\n场景 {summary['scenarios']}｜记忆召回 {summary['memory']['ok']}/{summary['memory']['n']}"
          f"｜用户隔离 {summary['isolation']['ok']}/{summary['isolation']['n']}"
          f"｜情绪共情 {summary['emotion']['ok']}/{summary['emotion']['n']}"
          f"｜人设 {summary['persona']['ok']}/{summary['persona']['n']}"
          f"｜抽取失败 {summary['extract_failed']}")
    for scenario in result["scenarios"]:
        for probe in scenario["probes"]:
            if not probe["ok"]:
                print(f"  记忆失败 {scenario['id']}：{probe['question']} -> {probe['reply']!r} 缺 {probe['missing']}")
        for probe in scenario["isolation"]:
            if not probe["ok"]:
                print(f"  隔离失败 {scenario['id']}：{probe['question']} -> {probe['reply']!r} 泄露 {probe['leaked']}")
        for probe in scenario["emotion_probes"]:
            if not probe["ok"]:
                print(f"  情绪失败 {scenario['id']}：{probe['question']} -> 策略 {probe['strategy']}"
                      f"（期望 {probe['expect_strategy']}）禁用语 {probe['forbidden']}"
                      f" 缺关键词 {probe['missing_keywords']}；回复 {probe['reply']!r}")
        if not scenario["persona"]["ok"]:
            print(f"  人设失败 {scenario['id']}：{scenario['persona']['violations']}")
    print(f"结果：{out / 'result.json'}")


def cmd_eval_emotion(args: argparse.Namespace) -> None:
    """情绪分类模型评测：准确率、macro-F1、混淆矩阵和每句耗时。"""
    setup = services_config(args, args.cfg)
    try:
        examples = emotion_evals.load_utterances(args.set)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
    model = build_emotion_model(setup)
    if model is None:
        sys.exit("情绪模型被关闭（companion.emotion.model=none），无法评测")
    out = out_dir(args.out, "emotion")
    print(f"情绪模型={setup.companion.emotion.model}  例子={len(examples)}  输出：{out}", flush=True)
    result = emotion_evals.evaluate(model, examples)
    save_json(out / "result.json", result)
    print()
    print(f"准确率 {result['accuracy']:.1%}  macro-F1 {result['macro_f1']:.3f}  "
          f"耗时均值 {result['latency_ms']['mean']:.1f}ms  P95 {result['latency_ms']['p95']:.1f}ms")
    rows = [[label, f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['f1']:.2f}"]
            for label, m in result["per_class"].items()]
    print(render_table(["类别", "精确率", "召回率", "F1"], rows))
    errors = [row for row in result["rows"] if row["gold"] != row["predicted"]]
    if errors:
        print(f"\n错分 {len(errors)} 条：")
        for row in errors:
            print(f"  {row['id']}  金标 {row['gold']} -> 预测 {row['predicted']}"
                  f"（{row['confidence']:.2f}）  {row['text']}")
    print(f"\n结果：{out / 'result.json'}")


def cmd_eval_rag(args: argparse.Namespace) -> None:
    """知识问答评测：20 道范围内看召回和答案，5 道范围外看有没有如实说不知道。"""
    setup = services_config(args, args.cfg)
    cases = json.loads((Path(args.set) / "questions.json").read_text(encoding="utf-8"))
    agent = build_agent(setup, build_llm(setup))
    out = out_dir(args.out, "rag")
    print(f"评测集={args.set}  输出：{out}", flush=True)
    result = asyncio.run(kb_evals.eval_rag(agent, cases,
                                           system_prompt=system_prompt(setup.lang, setup.long_replies, setup.profile)))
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
