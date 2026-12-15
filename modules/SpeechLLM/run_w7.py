#!/usr/bin/env python3
"""W7 端到端语音对话：预检、下载、构建、服务、实测与报表。

    python modules/SpeechLLM/run_w7.py doctor
    python modules/SpeechLLM/run_w7.py fetch
    python modules/SpeechLLM/run_w7.py build
    python modules/SpeechLLM/run_w7.py make-inputs
    python modules/SpeechLLM/run_w7.py demo --script modules/SpeechLLM/out/w7/dialogue_zh.json
    python modules/SpeechLLM/run_w7.py duplex-probe --mode audio --audio <wav>
    python modules/SpeechLLM/run_w7.py report --run-dir modules/SpeechLLM/results/w7-<时间戳>

脚本格式（`--script`）：

    {"turns": [{"audio": "user_1.wav", "text": "你好"}, ...]}

音频路径相对脚本目录；也可以直接给字符串列表。
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from w7lab.build import BuildConfig, build  # noqa: E402
from w7lab.demo import TurnInput, TurnResult  # noqa: E402
from w7lab.download import download_artifact, sha256_file  # noqa: E402
from w7lab.duplex import chunks_from_audio, chunks_from_case  # noqa: E402
from w7lab.inputs import DEFAULT_TTS_MODEL_DIR, make_dialogue_inputs  # noqa: E402
from w7lab.manifest import (  # noqa: E402
    MINICPM_O_45_GGUF,
    SOURCE_ARTIFACT,
    SUPPORTED_MODEL_SOURCES,
    default_build_dir,
    default_model_dir,
    default_results_dir,
    default_source_dir,
)
from w7lab.report import regenerate  # noqa: E402
from w7lab.session import SessionConfig, run_duplex_session, run_session  # noqa: E402
from w7lab.source import ensure_source  # noqa: E402


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _default_audio_dir(stamp: str) -> Path:
    return REPO_ROOT / "modules" / "SpeechLLM" / "out" / "w7" / f"w7-{stamp}"


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _query_gpu() -> dict | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    parts = [part.strip() for part in result.stdout.splitlines()[0].split(",")]
    if len(parts) != 3:
        return None
    try:
        return {
            "name": parts[0],
            "memory_total_mib": int(parts[1]),
            "memory_used_mib": int(parts[2]),
        }
    except ValueError:
        return None


def _tool_version(name: str) -> str:
    if shutil.which(name) is None:
        return "missing"
    try:
        result = subprocess.run(
            [name, "--version"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    text = (result.stdout or result.stderr).strip().splitlines()
    return text[0] if text else "unknown"


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": _query_gpu(),
        "cmake": _tool_version("cmake"),
        "nvcc": _tool_version("nvcc"),
        "g++": _tool_version("g++"),
    }


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _existing_dir(path: Path) -> Path:
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


class _ProgressPrinter:
    def __init__(self) -> None:
        self._last = 0.0

    def __call__(self, label: str, written: int, total: int | None) -> None:
        now = time.monotonic()
        if total is not None and written < total and now - self._last < 5.0:
            return
        self._last = now
        if total:
            print(f"[fetch] {label}: {written / 1e9:.2f}/{total / 1e9:.2f} GB", flush=True)
        else:
            print(f"[fetch] {label}: {written / 1e9:.2f} GB", flush=True)


def _doctor(args: argparse.Namespace) -> int:
    checks: list[tuple[str, str, bool]] = []
    gpu = _query_gpu()
    checks.append(
        (
            "GPU",
            f"{gpu['name']} {gpu['memory_total_mib']}MiB" if gpu else "nvidia-smi unavailable",
            gpu is not None,
        )
    )
    usage = shutil.disk_usage(_existing_dir(args.model_dir))
    checks.append(("disk free", f"{usage.free / 2**30:.1f} GiB", usage.free / 2**30 >= 10))
    for tool in ("cmake", "nvcc", "g++", "stdbuf"):
        version = _tool_version(tool)
        checks.append((tool, version, version not in ("missing", "unavailable")))

    models_ok = True
    for item in MINICPM_O_45_GGUF.files:
        path = args.model_dir / item.path
        size_ok = path.is_file() and path.stat().st_size == item.size
        if size_ok and getattr(args, "verify_sha", False):
            size_ok = sha256_file(path) == item.sha256
        models_ok = models_ok and size_ok
        checks.append(
            (
                f"model {item.path}",
                "ok" if size_ok else "missing or size/sha mismatch",
                size_ok,
            )
        )
    source_ok = (args.source_dir / "llama.cpp-omni" / "CMakeLists.txt").is_file()
    checks.append(("source", str(args.source_dir / "llama.cpp-omni"), source_ok))
    binary = args.build_dir / "bin" / "llama-omni-server"
    checks.append(("server binary", str(binary), binary.is_file()))

    for name, value, ok in checks:
        print(f"[{'OK' if ok else '--'}] {name}: {value}")
    required_ok = gpu is not None and models_ok and all(
        version not in ("missing", "unavailable")
        for tool, version in ((tool, _tool_version(tool)) for tool in ("cmake", "nvcc", "g++"))
    )
    return 0 if required_ok or not args.strict else 1


def _fetch(args: argparse.Namespace) -> int:
    if not args.skip_models:
        outcomes = download_artifact(
            MINICPM_O_45_GGUF,
            args.model_dir,
            args.source,
            lock_path=args.model_dir / "models.lock.json",
            progress=_ProgressPrinter(),
        )
        print(
            f"[fetch] {len(outcomes)} model files ready: {args.model_dir}",
            flush=True,
        )
    if not args.skip_source:
        outcome = ensure_source(
            SOURCE_ARTIFACT, args.source_dir, archive_path=args.source_archive
        )
        print(f"[fetch] source ready: {outcome.repo_dir}", flush=True)
    return 0


def _build(args: argparse.Namespace) -> int:
    source_dir = args.source_dir / "llama.cpp-omni"
    if not (source_dir / "CMakeLists.txt").is_file():
        print(f"[build] missing source: {source_dir}; run fetch first", file=sys.stderr)
        return 1
    config = BuildConfig(
        source_dir=source_dir,
        build_dir=args.build_dir,
        cuda=not args.cpu,
        cuda_architectures=args.cuda_arch,
        jobs=args.jobs,
        source_commit=SOURCE_ARTIFACT.commit,
    )
    result = build(config)
    print(f"[build] server: {result.server_binary}", flush=True)
    print(f"[build] log: {result.log_path}", flush=True)
    return 0


def _server_config(args: argparse.Namespace):
    from rawpipe.services.omni_server import OmniServerConfig

    model_path = args.model_dir / "MiniCPM-o-4_5-Q4_K_M.gguf"
    if not model_path.is_file():
        raise SystemExit(f"missing model: {model_path}")
    return OmniServerConfig(
        binary=args.build_dir / "bin" / "llama-omni-server",
        model_path=model_path,
        port=args.port or 9060,
        n_gpu_layers=args.n_gpu_layers,
        ctx_size=args.ctx_size,
        extra_args=tuple(args.server_arg),
        cwd=args.source_dir / "llama.cpp-omni",
        startup_timeout=args.startup_timeout,
    )


def _serve(args: argparse.Namespace) -> int:
    from rawpipe.services.omni_server import OmniServer

    config = _server_config(args)
    log_path = args.audio_dir / "server.log"
    server = OmniServer(config, log_path=log_path)
    server.start()
    print(f"[serve] {server.base_url} log={log_path}", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def _load_turns(args: argparse.Namespace) -> list[TurnInput]:
    if args.script and args.audio:
        raise SystemExit("use either --script or --audio, not both")
    if args.script:
        data = json.loads(args.script.read_text(encoding="utf-8"))
        raw = data["turns"] if isinstance(data, dict) else data
        turns = []
        for item in raw:
            if isinstance(item, str):
                audio, text = item, ""
            else:
                audio, text = item["audio"], item.get("text", "")
            path = Path(audio)
            if not path.is_absolute():
                path = args.script.parent / path
            turns.append(TurnInput(audio=path, text=text))
    elif args.audio:
        turns = [TurnInput(audio=path, text="") for path in args.audio]
    else:
        raise SystemExit("missing --script or --audio")
    for turn in turns:
        if not turn.audio.is_file():
            raise SystemExit(f"missing user audio: {turn.audio}")
    return turns


def _meta_extra(args: argparse.Namespace) -> dict:
    return {
        "command": sys.argv,
        "git_commit": _git_commit(),
        "environment": _environment(),
        "models_lock": _read_json(args.model_dir / "models.lock.json"),
        "build_lock": _read_json(args.build_dir / "build.lock.json"),
    }


def _print_turn(turn: TurnResult) -> None:
    timing = turn.timing
    first = "n/a" if timing.first_audio_ms is None else f"{timing.first_audio_ms:.0f}ms"
    last = "n/a" if timing.last_audio_ms is None else f"{timing.last_audio_ms:.0f}ms"
    print(
        f"[turn {turn.index + 1}] first_audio={first} last_audio={last} "
        f"tts_chunks={timing.tts_chunks} text={turn.assistant_text[:60]!r}",
        flush=True,
    )


def _session_config(
    args: argparse.Namespace, run_dir: Path, audio_dir: Path
) -> SessionConfig:
    return SessionConfig(
        binary=args.build_dir / "bin" / "llama-omni-server",
        model_dir=args.model_dir,
        source_dir=args.source_dir,
        run_dir=run_dir,
        audio_dir=audio_dir,
        port=args.port,
        ctx_size=args.ctx_size,
        n_gpu_layers=args.n_gpu_layers,
        media_type=2 if args.full_omni else 1,
        duplex_mode=args.duplex,
        tts_gpu_layers=args.tts_gpu_layers,
        token2wav_device=args.token2wav_device,
        startup_timeout=args.startup_timeout,
        quiet_sec=args.quiet_sec,
        tts_timeout=args.tts_timeout,
        duplex_drain_sec=getattr(args, "duplex_drain_sec", 2.0),
        extra_server_args=tuple(args.server_arg),
        source_commit=SOURCE_ARTIFACT.commit,
    )


def _run_demo(args: argparse.Namespace) -> int:
    turns = _load_turns(args)
    stamp = _stamp()
    run_dir = args.run_dir or (default_results_dir() / f"w7-{stamp}")
    audio_dir = args.audio_dir or _default_audio_dir(stamp)
    config = _session_config(args, run_dir, audio_dir)
    result = run_session(
        config, turns, on_turn=_print_turn, meta_extra=_meta_extra(args)
    )
    print(f"[run] summary: {result.paths['summary']}", flush=True)
    print(f"[run] dialogue: {result.dialogue_audio}", flush=True)
    return 0


def _make_inputs(args: argparse.Namespace) -> int:
    audio_paths, script_path = make_dialogue_inputs(
        args.out_dir,
        tts_model_dir=args.tts_model_dir,
        speaker=args.speaker,
    )
    print(f"[inputs] {len(audio_paths)} wavs: {args.out_dir}", flush=True)
    print(f"[inputs] script: {script_path}", flush=True)
    return 0


def _duplex_probe(args: argparse.Namespace) -> int:
    stamp = _stamp()
    run_dir = args.run_dir or (default_results_dir() / f"w7-duplex-{args.mode}-{stamp}")
    audio_dir = args.audio_dir or _default_audio_dir(f"duplex-{args.mode}-{stamp}")
    if args.mode == "audio":
        if args.audio is None:
            raise SystemExit("--mode audio requires --audio")
        chunks = chunks_from_audio(
            args.audio, audio_dir / "input_chunks", silence_chunks=args.silence
        )
        args.full_omni = False
    else:
        if not args.case_prefix:
            raise SystemExit("--mode omni requires --case-prefix")
        chunks = chunks_from_case(args.case_prefix, args.limit)
        args.full_omni = True
    args.duplex = True
    config = _session_config(args, run_dir, audio_dir)
    result = run_duplex_session(config, chunks, meta_extra=_meta_extra(args))
    speak = sum(1 for item in result.chunks if item.speak)
    listen = sum(1 for item in result.chunks if item.listen)
    print(
        f"[duplex] mode={args.mode} chunks={len(result.chunks)} speak={speak} "
        f"listen={listen} tts_wavs={len(result.tts_wavs)}",
        flush=True,
    )
    print(f"[duplex] summary: {result.paths['summary']}", flush=True)
    return 0


def _report(args: argparse.Namespace) -> int:
    paths = regenerate(args.run_dir)
    print(paths["summary"])
    return 0


def _all(args: argparse.Namespace) -> int:
    rc = _doctor(args)
    if rc != 0:
        return rc
    rc = _fetch(args)
    if rc != 0:
        return rc
    rc = _build(args)
    if rc != 0:
        return rc
    if args.script or args.audio:
        return _run_demo(args)
    return 0


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-dir", type=Path, default=default_model_dir())
    parser.add_argument("--source-dir", type=Path, default=default_source_dir())
    parser.add_argument("--build-dir", type=Path, default=default_build_dir())


def _add_server(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--server-arg", action="append", default=[])


def _add_session(parser: argparse.ArgumentParser) -> None:
    _add_server(parser)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--duplex", action="store_true")
    parser.add_argument("--full-omni", action="store_true", help="media_type=2")
    parser.add_argument("--tts-gpu-layers", type=int, default=100)
    parser.add_argument("--token2wav-device", default="gpu:0")
    parser.add_argument("--quiet-sec", type=float, default=0.75)
    parser.add_argument("--tts-timeout", type=float, default=120.0)


def _add_turns(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--script", type=Path, default=None)
    parser.add_argument("--audio", type=Path, action="append", default=[])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor_parser = sub.add_parser("doctor", help="检查 GPU、磁盘、工具链、模型与源码")
    _add_common(doctor_parser)
    doctor_parser.add_argument("--verify-sha", action="store_true")
    doctor_parser.add_argument("--strict", action="store_true")
    doctor_parser.set_defaults(func=_doctor)

    fetch_parser = sub.add_parser("fetch", help="下载 GGUF 与 llama.cpp-omni 源码")
    _add_common(fetch_parser)
    fetch_parser.add_argument("--source", choices=SUPPORTED_MODEL_SOURCES, default="modelscope")
    fetch_parser.add_argument("--skip-models", action="store_true")
    fetch_parser.add_argument("--skip-source", action="store_true")
    fetch_parser.add_argument(
        "--source-archive",
        type=Path,
        default=None,
        help="复用已下载的源码包（需自行确认对应固定 commit）",
    )
    fetch_parser.set_defaults(func=_fetch)

    build_parser = sub.add_parser("build", help="编译 llama-omni-server / llama-omni-cli")
    _add_common(build_parser)
    build_parser.add_argument("--cpu", action="store_true")
    build_parser.add_argument("--cuda-arch", default="75")
    build_parser.add_argument("--jobs", type=int, default=None)
    build_parser.set_defaults(func=_build)

    serve_parser = sub.add_parser("serve", help="只启动 llama-omni-server，便于手工调试")
    _add_common(serve_parser)
    _add_server(serve_parser)
    serve_parser.add_argument("--audio-dir", type=Path, default=_default_audio_dir(_stamp()))
    serve_parser.set_defaults(func=_serve)

    for name, func in (("smoke", _run_demo), ("demo", _run_demo)):
        run_parser = sub.add_parser(name, help="端到端语音对话（smoke 与 demo 流程相同）")
        _add_common(run_parser)
        _add_session(run_parser)
        _add_turns(run_parser)
        run_parser.set_defaults(func=func)

    inputs_parser = sub.add_parser("make-inputs", help="用本地 Kokoro TTS 生成 5 轮演示用户语音")
    inputs_parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "modules" / "SpeechLLM" / "out" / "w7" / "inputs",
    )
    inputs_parser.add_argument("--tts-model-dir", type=Path, default=Path(DEFAULT_TTS_MODEL_DIR))
    inputs_parser.add_argument("--speaker", default="zf_001")
    inputs_parser.set_defaults(func=_make_inputs)

    probe_parser = sub.add_parser("duplex-probe", help="全双工探测：audio-only 或 omni+vision")
    _add_common(probe_parser)
    _add_server(probe_parser)
    probe_parser.add_argument("--run-dir", type=Path, default=None)
    probe_parser.add_argument("--audio-dir", type=Path, default=None)
    probe_parser.add_argument("--tts-gpu-layers", type=int, default=100)
    probe_parser.add_argument("--token2wav-device", default="gpu:0")
    probe_parser.add_argument("--quiet-sec", type=float, default=0.75)
    probe_parser.add_argument("--tts-timeout", type=float, default=120.0)
    probe_parser.add_argument("--duplex-drain-sec", type=float, default=2.0)
    probe_parser.add_argument("--mode", choices=("audio", "omni"), default="audio")
    probe_parser.add_argument("--audio", type=Path, default=None)
    probe_parser.add_argument("--case-prefix", default=None)
    probe_parser.add_argument("--limit", type=int, default=36)
    probe_parser.add_argument("--silence", type=int, default=8)
    probe_parser.set_defaults(func=_duplex_probe)

    report_parser = sub.add_parser("report", help="从已有 latency.jsonl/resources.csv 重生成报表")
    report_parser.add_argument("--run-dir", type=Path, required=True)
    report_parser.set_defaults(func=_report)

    all_parser = sub.add_parser("all", help="doctor + fetch + build，可选继续跑 demo")
    _add_common(all_parser)
    all_parser.add_argument("--strict", action="store_true")
    all_parser.add_argument("--source", choices=SUPPORTED_MODEL_SOURCES, default="modelscope")
    all_parser.add_argument("--skip-models", action="store_true")
    all_parser.add_argument("--skip-source", action="store_true")
    all_parser.add_argument("--source-archive", type=Path, default=None)
    all_parser.add_argument("--cpu", action="store_true")
    all_parser.add_argument("--cuda-arch", default="75")
    all_parser.add_argument("--jobs", type=int, default=None)
    _add_session(all_parser)
    _add_turns(all_parser)
    all_parser.set_defaults(func=_all)

    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
