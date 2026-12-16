"""路线 2：单工端到端引擎（MiniCPM-o 4.5 + llama-omni-server）。

外部 VAD / 语义端点决定回合边界（会话状态机负责），这里只做回合内的理解与生成：
    用户说话时：上游 PCM 按 1 秒切片流式 prefill（保留最后 1 秒不提交，避免把会被裁掉的句尾静音送进模型）
    判说完后：补齐最后一片，调用 decode（SSE 文本 + round_XXX/tts_wav/*.wav 音频）
    回复播放时：按 WAV 序号边生成边读帧，写进会话的下行队列
    外部打断：POST /v1/stream/interrupt，让服务端 break_event 停掉本次生成

一次会话（一个浏览器连接 / 一个回放 WAV）对应一个 llama-omni 会话；结束时丢弃上下文。
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator

import numpy as np

from ..audio.format import PLAY_FRAME_SEC, iter_frames, read_wav_mono16, resample, write_wav
from ..core.config import E2ESettings, SessionConfig
from ..core.tracing import TraceEvent, TurnTrace, now
from ..dialog.conversation import Conversation
from ..dialog.engine import EngineSession, ReplyAudio, StopCheck, Utterance
from ..dialog.prompt import PromptSource, TurnPrompt
from ..services.llm import ToolRecord
from ..services.omni_client import DecodeEvent, OmniClient
from ..services.omni_server import OmniServer, OmniServerConfig, free_port

OMNI_SAMPLE_RATE = 24000
PREFILL_SAMPLE_RATE = 16000
PREFILL_CHUNK_BYTES = PREFILL_SAMPLE_RATE * 2      # 1 秒 16k/16bit
PREFILL_HOLD_BYTES = PREFILL_SAMPLE_RATE * 2       # 保留最后 1 秒，等到判说完再按裁剪后的音频补齐
TTS_POLL_SEC = 0.02
NO_AUDIO_GRACE_SEC = 5.0


class OmniError(RuntimeError):
    """llama-omni-server 起不来、模型文件缺失、生成或取音频失败。"""


def _wav_index(path: Path) -> int | None:
    try:
        return int(path.stem.split("_", 1)[1])
    except (IndexError, ValueError):
        return None


def _tts_files(round_dir: Path) -> list[tuple[int, Path]]:
    wav_dir = round_dir / "tts_wav"
    if not wav_dir.is_dir():
        return []
    files: list[tuple[int, Path]] = []
    for path in wav_dir.glob("wav_*.wav"):
        index = _wav_index(path)
        if index is not None:
            files.append((index, path))
    return sorted(files)


def _generation_done_index(round_dir: Path) -> int | None:
    flag = round_dir / "tts_wav" / "generation_done.flag"
    try:
        return int(flag.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_wav_as_pcm(path: Path, sample_rate: int) -> bytes:
    pcm, rate = read_wav_mono16(path)
    if rate != sample_rate:
        x = np.frombuffer(pcm, np.int16)
        pcm = np.round(resample(x, rate, sample_rate)).astype(np.int16).tobytes()
    return pcm


@dataclass
class _PrefillTurn:
    queue: asyncio.Queue
    chunk_dir: Path
    pending: bytearray = field(default_factory=bytearray)
    queued_bytes: int = 0
    task: asyncio.Task | None = None
    error: BaseException | None = None


@dataclass
class _Generation:
    round_idx: int
    round_dir: Path
    queue: asyncio.Queue
    done: threading.Event
    text: str = ""
    text_taken: int = 0
    sse_done: bool = False
    sse_done_time: float = 0.0
    thread: threading.Thread | None = None


class OmniSimplexEngine:
    """进程级：持有 llama-omni-server 子进程和客户端，所有会话串行复用。"""

    sample_rate = OMNI_SAMPLE_RATE
    supports_proactive = False

    def __init__(self, settings: E2ESettings, models_root: Path):
        self.settings = settings
        w7 = Path(models_root) / "w7"
        self.binary = Path(settings.binary) if settings.binary else w7 / "build" / "bin" / "llama-omni-server"
        self.source_dir = Path(settings.source_dir) if settings.source_dir else w7 / "src" / "llama.cpp-omni"
        self.model_dir = Path(settings.model_dir) if settings.model_dir else w7 / "models"
        self.model_file = settings.model_file
        self.ref_audio = (Path(settings.ref_audio) if settings.ref_audio
                          else self.source_dir / "tools" / "omni" / "assets" / "default_ref_audio" / "default_ref_audio.wav")
        self._server: OmniServer | None = None
        self._client: OmniClient | None = None
        self._work_dir: Path | None = None
        self._closed = False

    def start(self) -> None:
        if self._server is not None:
            return
        missing = [str(path) for path in (self.binary, self.source_dir, self.model_dir, self.ref_audio)
                   if not path.exists()]
        model_path = self.model_dir / self.model_file
        if not model_path.is_file():
            missing.append(str(model_path))
        if missing:
            raise OmniError("路线 2 缺文件：" + "、".join(dict.fromkeys(missing)))
        self._work_dir = Path(tempfile.mkdtemp(prefix="rawpipe-omni-"))
        port = self.settings.port or free_port(self.settings.host)
        server_config = OmniServerConfig(
            binary=self.binary,
            model_path=model_path,
            host=self.settings.host,
            port=port,
            n_gpu_layers=self.settings.n_gpu_layers,
            ctx_size=self.settings.ctx_size,
            extra_args=tuple(self.settings.extra_args),
            cwd=self.source_dir,
            startup_timeout=self.settings.startup_timeout,
        )
        server = OmniServer(server_config, self._work_dir / "server.log")
        try:
            server.start()
        except Exception as exc:
            server.stop()
            raise OmniError(f"llama-omni-server 启动失败：{exc}") from exc
        self._server = server
        self._client = OmniClient(server.base_url)

    @property
    def server_log(self) -> Path | None:
        return None if self._work_dir is None else self._work_dir / "server.log"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        server, work_dir = self._server, self._work_dir
        self._server = None
        self._client = None
        self._work_dir = None
        if server is not None:
            server.stop()
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def open_session(self, *, prompt_source: PromptSource | None,
                     config: SessionConfig) -> EngineSession:
        if self._client is None or self._work_dir is None:
            if self._closed:
                raise OmniError("llama-omni 引擎已经关闭")
            self.start()
        assert self._client is not None and self._work_dir is not None
        return OmniSimplexSession(self, self._client, self.settings, config, self._work_dir)


class OmniSimplexSession:
    sample_rate = OMNI_SAMPLE_RATE

    def __init__(self, engine: OmniSimplexEngine, client: OmniClient, settings: E2ESettings,
                 config: SessionConfig, work_dir: Path):
        self.engine = engine
        self.client = client
        self.settings = settings
        self.config = config
        self._session_dir = Path(tempfile.mkdtemp(prefix="session-", dir=work_dir))
        self._next_round = 0
        self._input_seq = 0
        self._prefill_lock = asyncio.Lock()
        self._prefill_tasks: set[asyncio.Task] = set()
        self._active_input: _PrefillTurn | None = None
        self._turns: dict[int, _PrefillTurn] = {}
        self._active_generation: _Generation | None = None
        self._generating = False
        self._synthesizing = False

    @property
    def generating(self) -> bool:
        return self._generating

    @property
    def synthesizing(self) -> bool:
        return self._synthesizing

    async def open(self) -> None:
        await asyncio.to_thread(self._open_sync)

    def _open_sync(self) -> None:
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self.client.omni_init(
            media_type=1,
            duplex_mode=False,
            output_dir=self._session_dir,
            use_tts=True,
            tts_gpu_layers=self.settings.tts_gpu_layers,
            token2wav_device=self.settings.token2wav_device,
        )
        # llama-omni-server 的 omni_init 不执行 index=0 prefill；单独送一次系统 prompt + 参考音色
        self.client.prefill(self.engine.ref_audio, cnt=0)

    async def close(self) -> None:
        try:
            await self.cancel()
            tasks = list(self._prefill_tasks)
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            self._prefill_tasks.clear()
            self._turns.clear()
            self._active_input = None
        finally:
            shutil.rmtree(self._session_dir, ignore_errors=True)

    def begin_utterance(self) -> None:
        self._input_seq += 1
        chunk_dir = self._session_dir / f"prefill_{self._input_seq:04d}"
        turn = _PrefillTurn(queue=asyncio.Queue(), chunk_dir=chunk_dir)
        turn.task = asyncio.create_task(self._prefill_worker(turn))
        self._prefill_tasks.add(turn.task)
        turn.task.add_done_callback(self._prefill_tasks.discard)
        self._active_input = turn

    async def feed_utterance(self, frame: bytes) -> str:
        turn = self._active_input
        if turn is None:
            return ""
        turn.pending.extend(frame)
        while len(turn.pending) >= PREFILL_CHUNK_BYTES + PREFILL_HOLD_BYTES:
            chunk = bytes(turn.pending[:PREFILL_CHUNK_BYTES])
            del turn.pending[:PREFILL_CHUNK_BYTES]
            turn.queued_bytes += PREFILL_CHUNK_BYTES
            turn.queue.put_nowait(chunk)
        return ""

    async def end_utterance(self, pcm: bytes) -> Utterance:
        turn = self._active_input
        self._active_input = None
        utterance = Utterance(pcm=pcm, text=None)
        if turn is None:
            return utterance
        suffix = pcm[turn.queued_bytes:] if turn.queued_bytes < len(pcm) else b""
        turn.pending.clear()
        for offset in range(0, len(suffix), PREFILL_CHUNK_BYTES):
            chunk = suffix[offset:offset + PREFILL_CHUNK_BYTES]
            if len(chunk) < PREFILL_CHUNK_BYTES:
                chunk = chunk + bytes(PREFILL_CHUNK_BYTES - len(chunk))
            turn.queue.put_nowait(chunk)
        turn.queue.put_nowait(None)
        self._turns[id(utterance)] = turn
        return utterance

    async def _prefill_worker(self, turn: _PrefillTurn) -> None:
        cnt = 1
        await asyncio.to_thread(turn.chunk_dir.mkdir, parents=True, exist_ok=True)
        try:
            async with self._prefill_lock:
                while True:
                    chunk = await turn.queue.get()
                    if chunk is None:
                        return
                    if turn.error is not None:
                        continue
                    path = turn.chunk_dir / f"chunk_{cnt:04d}.wav"
                    await asyncio.to_thread(write_wav, path, chunk, PREFILL_SAMPLE_RATE)
                    await asyncio.to_thread(self.client.prefill, path, cnt=cnt)
                    cnt += 1
        except asyncio.CancelledError:
            raise
        except BaseException as exc:          # noqa: BLE001 - 交给 prepare_utterance 在状态机里抛出
            turn.error = exc

    async def prepare_utterance(self, utterance: Utterance, *, trace: TurnTrace) -> Utterance:
        turn = self._turns.get(id(utterance))
        if turn is not None:
            if turn.task is not None:
                await turn.task
            if turn.error is not None:
                self._turns.pop(id(utterance), None)
                raise turn.error
        trace.mark(TraceEvent.UTTERANCE_READY)
        return utterance

    async def reply_proactive(self, turn_prompt: TurnPrompt, *, trace: TurnTrace, config: SessionConfig,
                              conversation: Conversation, should_stop: StopCheck,
                              tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        raise RuntimeError("单工端到端路线不支持主动开场")
        yield  # pragma: no cover

    async def cancel(self) -> None:
        gen = self._active_generation
        self._active_generation = None
        self._generating = False
        self._synthesizing = False
        if gen is None:
            return
        try:
            await asyncio.to_thread(self.client.interrupt)
        except Exception as exc:              # noqa: BLE001 - 打断失败不能掩盖轨迹，留下日志
            print(f"[omni] 发送打断失败：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        try:
            await asyncio.wait_for(asyncio.to_thread(gen.done.wait), timeout=5.0)
        except asyncio.TimeoutError:
            print("[omni] 打断后 5 秒内服务端 decode 没有退出", file=sys.stderr, flush=True)

    async def reply(self, utterance: Utterance, *, trace: TurnTrace, config: SessionConfig,
                    conversation: Conversation, should_stop: StopCheck,
                    tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        turn = self._turns.pop(id(utterance), None)
        if turn is not None:
            if turn.task is not None:
                await turn.task
            if turn.error is not None:
                raise turn.error
        if self._active_generation is not None:
            await self.cancel()
        round_idx = self._next_round
        self._next_round += 1
        round_dir = self._session_dir / f"round_{round_idx:03d}"
        gen = self._start_decode(round_idx, round_dir)
        sse_task = asyncio.create_task(self._consume_sse(gen, trace))
        seen: set[int] = set()
        part_id = 0
        first_audio = False
        deadline = now() + self.settings.tts_timeout
        normal = False
        try:
            while True:
                if should_stop():
                    return
                if sse_task.done():
                    exc = sse_task.exception() if not sse_task.cancelled() else None
                    if exc is not None:
                        raise exc
                files = _tts_files(round_dir)
                for index, path in files:
                    if index in seen:
                        continue
                    seen.add(index)
                    pcm = await asyncio.to_thread(_read_wav_as_pcm, path, self.sample_rate)
                    part = self._take_text(gen)
                    if part:
                        trace.text.setdefault("sentences", []).append(part)
                    part_id += 1
                    for frame in iter_frames(pcm, int(self.sample_rate * PLAY_FRAME_SEC) * 2):
                        if should_stop():
                            return
                        if not first_audio:
                            trace.mark(TraceEvent.TTS_FIRST_AUDIO)
                            first_audio = True
                        yield ReplyAudio(pcm=frame, part=part, part_id=part_id)
                done_index = _generation_done_index(round_dir)
                if done_index is not None and done_index in seen:
                    break
                if gen.sse_done and not seen and now() - gen.sse_done_time >= NO_AUDIO_GRACE_SEC:
                    break                     # 模型没有产出语音
                if now() > deadline:
                    raise OmniError(f"等待 TTS 音频超时（{self.settings.tts_timeout:.0f}s）")
                await asyncio.sleep(TTS_POLL_SEC)
            await sse_task
            trace.mark(TraceEvent.TTS_LAST_AUDIO)
            normal = True
        finally:
            if normal:
                self._generating = False
                self._synthesizing = False
                if self._active_generation is gen:
                    self._active_generation = None
            else:
                sse_task.cancel()
                await asyncio.gather(sse_task, return_exceptions=True)
                if self._active_generation is not gen:
                    # 已被 cancel() 接手；这里不用再动
                    pass

    def _start_decode(self, round_idx: int, round_dir: Path) -> _Generation:
        loop = asyncio.get_running_loop()
        gen = _Generation(round_idx=round_idx, round_dir=round_dir, queue=asyncio.Queue(),
                          done=threading.Event())

        def push(item) -> None:
            try:
                loop.call_soon_threadsafe(gen.queue.put_nowait, item)
            except RuntimeError:
                pass

        def run() -> None:
            try:
                for event in self.client.decode(round_idx=round_idx):
                    push(event)
            except BaseException as exc:      # noqa: BLE001 - 交给消费方抛出
                push(exc)
            finally:
                push(None)
                gen.done.set()

        gen.thread = threading.Thread(target=run, name="omni-decode", daemon=True)
        self._active_generation = gen
        self._generating = True
        self._synthesizing = True
        gen.thread.start()
        return gen

    async def _consume_sse(self, gen: _Generation, trace: TurnTrace) -> None:
        first = True
        try:
            while True:
                item = await gen.queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, DecodeEvent) and item.content:
                    if first:
                        trace.mark(TraceEvent.LLM_FIRST_TOKEN)
                        first = False
                    trace.text["reply_raw"] = trace.text.get("reply_raw", "") + item.content
                    gen.text += item.content
            trace.mark(TraceEvent.LLM_LAST_TOKEN)
        finally:
            gen.sse_done = True
            gen.sse_done_time = now()
            self._generating = False

    @staticmethod
    def _take_text(gen: _Generation) -> str:
        if gen.text_taken >= len(gen.text):
            return ""
        part = gen.text[gen.text_taken:]
        gen.text_taken = len(gen.text)
        return part


class FakeOmniSession:
    """假端到端会话：按固定文本产哔声帧，不加载模型，用来测通道和状态机。"""

    def __init__(self, config: SessionConfig, reply: str):
        self.config = config
        self.reply_text = reply
        self.utterances: list[bytes] = []
        self.cancelled = 0
        self.active = False
        self._buffer = bytearray()

    @property
    def generating(self) -> bool:
        return self.active

    @property
    def synthesizing(self) -> bool:
        return self.active

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        self.active = False

    def begin_utterance(self) -> None:
        self._buffer.clear()

    async def feed_utterance(self, frame: bytes) -> str:
        self._buffer.extend(frame)
        return ""

    async def end_utterance(self, pcm: bytes) -> Utterance:
        self.utterances.append(pcm)
        return Utterance(pcm=pcm, text=None)

    async def prepare_utterance(self, utterance: Utterance, *, trace: TurnTrace) -> Utterance:
        trace.mark(TraceEvent.UTTERANCE_READY)
        return utterance

    async def reply_proactive(self, turn_prompt: TurnPrompt, *, trace: TurnTrace, config: SessionConfig,
                              conversation: Conversation, should_stop: StopCheck,
                              tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        raise RuntimeError("单工端到端路线不支持主动开场")
        yield  # pragma: no cover

    async def cancel(self) -> None:
        self.cancelled += 1
        self.active = False

    async def reply(self, utterance: Utterance, *, trace: TurnTrace, config: SessionConfig,
                    conversation: Conversation, should_stop: StopCheck,
                    tool_log: list[ToolRecord]) -> AsyncIterator[ReplyAudio]:
        self.active = True
        trace.text["reply_raw"] = self.reply_text
        trace.mark(TraceEvent.LLM_FIRST_TOKEN)
        frame_samples = int(24000 * PLAY_FRAME_SEC)
        frame = (np.ones(frame_samples, dtype=np.int16) * 800).tobytes()
        n_frames = max(1, int(len(self.reply_text) * 0.2 / PLAY_FRAME_SEC))
        first = True
        try:
            for _ in range(n_frames):
                if should_stop():
                    return
                if first:
                    trace.mark(TraceEvent.TTS_FIRST_AUDIO)
                    first = False
                await asyncio.sleep(0.002)
                yield ReplyAudio(pcm=frame, part=self.reply_text, part_id=1)
            trace.mark(TraceEvent.TTS_LAST_AUDIO)
        finally:
            self.active = False


class FakeOmniSimplexEngine:
    sample_rate = OMNI_SAMPLE_RATE
    supports_proactive = False

    def __init__(self, reply: str = "你好，我是端到端助手。", config: SessionConfig | None = None):
        self.reply = reply
        self.sessions: list[FakeOmniSession] = []

    def open_session(self, *, prompt_source: PromptSource | None,
                     config: SessionConfig) -> EngineSession:
        session = FakeOmniSession(config, self.reply)
        self.sessions.append(session)
        return session
