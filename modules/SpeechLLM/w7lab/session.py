"""W7 会话编排：启动服务、初始化模型、跑单工多轮或双工探测、采样资源、写结果。"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .audio import tts_wav_files
from rawpipe.services.omni_client import OmniClient
from .demo import TurnInput, TurnResult, run_dialogue, write_dialogue
from .duplex import DuplexChunk, DuplexChunkResult, classify_events
from .metrics import ResourceSampler, ResourceSummary
from .report import write_duplex_result, write_results
from rawpipe.services.omni_server import OmniServer, OmniServerConfig, free_port


@dataclass(frozen=True)
class SessionConfig:
    binary: Path
    model_dir: Path
    source_dir: Path
    run_dir: Path
    audio_dir: Path
    port: int | None = None
    ctx_size: int = 4096
    n_gpu_layers: int = 99
    media_type: int = 1
    duplex_mode: bool = False
    use_tts: bool = True
    tts_gpu_layers: int = 100
    token2wav_device: str = "gpu:0"
    startup_timeout: float = 180.0
    quiet_sec: float = 0.75
    tts_timeout: float = 120.0
    duplex_drain_sec: float = 2.0
    extra_server_args: tuple[str, ...] = ()
    model_file: str = "MiniCPM-o-4_5-Q4_K_M.gguf"
    ref_audio: Path | None = None
    source_commit: str = ""

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir) / self.model_file

    @property
    def source_repo_dir(self) -> Path:
        return Path(self.source_dir) / "llama.cpp-omni"

    @property
    def reference_audio(self) -> Path:
        if self.ref_audio is not None:
            return Path(self.ref_audio).resolve()
        return (
            self.source_repo_dir
            / "tools"
            / "omni"
            / "assets"
            / "default_ref_audio"
            / "default_ref_audio.wav"
        ).resolve()


@dataclass(frozen=True)
class SessionResult:
    turns: list[TurnResult]
    resources: ResourceSummary
    paths: dict[str, Path]
    server_log: Path
    dialogue_audio: Path
    dialogue_text: Path
    meta: dict


@dataclass(frozen=True)
class DuplexProbeResult:
    chunks: list[DuplexChunkResult]
    tts_wavs: list[Path]
    resources: ResourceSummary
    paths: dict[str, Path]
    server_log: Path
    meta: dict


def _env_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _prepare_dirs(config: SessionConfig) -> tuple[Path, Path, Path]:
    run_dir = Path(config.run_dir).resolve()
    audio_dir = Path(config.audio_dir).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    server_output_dir = audio_dir / "server_output"
    if server_output_dir.exists():
        shutil.rmtree(server_output_dir)
    server_output_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir, run_dir, server_output_dir


def _make_server(config: SessionConfig, port: int, log_path: Path) -> OmniServer:
    return OmniServer(
        OmniServerConfig(
            binary=Path(config.binary).resolve(),
            model_path=config.model_path.resolve(),
            port=port,
            n_gpu_layers=config.n_gpu_layers,
            ctx_size=config.ctx_size,
            extra_args=config.extra_server_args,
            cwd=config.source_repo_dir.resolve(),
            startup_timeout=config.startup_timeout,
        ),
        log_path=Path(log_path).resolve(),
    )


def _initialize(client: OmniClient, config: SessionConfig, server_output_dir: Path, ref_audio: Path) -> float:
    started = time.monotonic()
    client.omni_init(
        media_type=config.media_type,
        duplex_mode=config.duplex_mode,
        output_dir=server_output_dir,
        use_tts=config.use_tts,
        tts_gpu_layers=config.tts_gpu_layers,
        token2wav_device=config.token2wav_device,
    )
    # llama-omni-server 的 omni_init 不执行 index=0 prefill；单独送一次
    # 系统 prompt + 参考音色初始化，并启动 LLM/TTS 线程。
    client.prefill(ref_audio, cnt=0)
    return time.monotonic() - started


def _base_meta(
    config: SessionConfig,
    server: OmniServer,
    port: int,
    log_path: Path,
    audio_dir: Path,
    run_dir: Path,
    ref_audio: Path,
    started_at: str,
    model_load_sec: float,
    meta_extra: dict | None,
) -> dict:
    meta = {
        "model": "MiniCPM-o 4.5 Q4_K_M",
        "model_revision": "47eeee5b877167846601d816a192f9a2ee62fc25",
        "source_commit": config.source_commit,
        "started_at": started_at,
        "finished_at": _env_now(),
        "model_load_sec": model_load_sec,
        "audio_dir": str(audio_dir),
        "run_dir": str(run_dir),
        "reference_audio": str(ref_audio),
        "server": {
            "command": server.config.command(),
            "log": str(log_path),
            "port": port,
        },
        "session": {
            "media_type": config.media_type,
            "duplex_mode": config.duplex_mode,
            "use_tts": config.use_tts,
            "ctx_size": config.ctx_size,
            "n_gpu_layers": config.n_gpu_layers,
            "tts_gpu_layers": config.tts_gpu_layers,
            "token2wav_device": config.token2wav_device,
        },
    }
    if meta_extra:
        meta = {**meta_extra, **meta}
    return meta


def run_session(
    config: SessionConfig,
    turns: list[TurnInput],
    *,
    on_turn: Callable[[TurnResult], None] | None = None,
    meta_extra: dict | None = None,
) -> SessionResult:
    audio_dir, run_dir, server_output_dir = _prepare_dirs(config)
    log_path = audio_dir / "server.log"
    port = config.port or free_port()
    ref_audio = config.reference_audio
    if not ref_audio.is_file():
        raise FileNotFoundError(f"reference audio not found: {ref_audio}")

    server = _make_server(config, port, log_path)
    started_at = _env_now()
    sampler: ResourceSampler | None = None
    server.start()
    try:
        sampler = ResourceSampler(server.pid, interval=0.1)
        sampler.start()
        client = OmniClient(server.base_url)
        model_load_sec = _initialize(client, config, server_output_dir, ref_audio)
        turn_results = run_dialogue(
            client,
            turns,
            server_output_dir,
            log_path,
            quiet_sec=config.quiet_sec,
            tts_timeout=config.tts_timeout,
            on_turn=on_turn,
        )
        resources = sampler.stop()
        sampler = None
    finally:
        if sampler is not None:
            sampler.stop()
        server.stop()

    dialogue_audio, dialogue_text = write_dialogue(turn_results, audio_dir)
    meta = _base_meta(
        config,
        server,
        port,
        log_path,
        audio_dir,
        run_dir,
        ref_audio,
        started_at,
        model_load_sec,
        meta_extra,
    )
    paths = write_results(run_dir, turn_results, resources, meta)
    return SessionResult(
        turns=turn_results,
        resources=resources,
        paths=paths,
        server_log=log_path,
        dialogue_audio=dialogue_audio,
        dialogue_text=dialogue_text,
        meta=meta,
    )


def run_duplex_session(
    config: SessionConfig,
    chunks: list[DuplexChunk],
    *,
    meta_extra: dict | None = None,
) -> DuplexProbeResult:
    """按 1:1 的 prefill/decode 节奏跑全双工探测，记录资源与模型输出。"""

    audio_dir, run_dir, server_output_dir = _prepare_dirs(config)
    log_path = audio_dir / "server.log"
    port = config.port or free_port()
    ref_audio = config.reference_audio
    if not ref_audio.is_file():
        raise FileNotFoundError(f"reference audio not found: {ref_audio}")

    server = _make_server(config, port, log_path)
    started_at = _env_now()
    sampler: ResourceSampler | None = None
    results: list[DuplexChunkResult] = []
    server.start()
    try:
        sampler = ResourceSampler(server.pid, interval=0.1)
        sampler.start()
        client = OmniClient(server.base_url)
        model_load_sec = _initialize(client, config, server_output_dir, ref_audio)
        for index, chunk in enumerate(chunks, start=1):
            client.prefill(chunk.audio, cnt=index, img_path=chunk.image)
            started = time.monotonic()
            events = list(client.decode(debug_dir=server_output_dir))
            speak, listen, text = classify_events(events)
            results.append(
                DuplexChunkResult(
                    index=index,
                    speak=speak,
                    listen=listen,
                    text=text,
                    decode_sec=time.monotonic() - started,
                )
            )
        time.sleep(config.duplex_drain_sec)
        tts_wavs = tts_wav_files(server_output_dir)
        resources = sampler.stop()
        sampler = None
    finally:
        if sampler is not None:
            sampler.stop()
        server.stop()

    meta = _base_meta(
        config,
        server,
        port,
        log_path,
        audio_dir,
        run_dir,
        ref_audio,
        started_at,
        model_load_sec,
        meta_extra,
    )
    meta["duplex"] = {
        "chunks": len(results),
        "speak_chunks": sum(1 for item in results if item.speak),
        "listen_chunks": sum(1 for item in results if item.listen),
        "tts_wav_count": len(tts_wavs),
    }
    paths = write_duplex_result(run_dir, results, resources, meta, tts_wavs)
    return DuplexProbeResult(
        chunks=results,
        tts_wavs=tts_wavs,
        resources=resources,
        paths=paths,
        server_log=log_path,
        meta=meta,
    )
