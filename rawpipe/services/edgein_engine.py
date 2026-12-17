"""路线 3/4 的全双工引擎：EdgeIn-Omni-2B-INT8 服务进程 + /v1/realtime 会话。

EdgeInDuplexEngine 管服务端子进程的生命周期；EdgeInDuplexSession 是一条会话的
WebSocket 客户端。FakeDuplexEngine 不加载模型，按输入音量模拟起停、回答、打断和完成。
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio.format import FRAME_SEC, PLAY_FRAME_SEC, rms_db
from ..core.config import EdgeInSettings, SessionConfig
from ..dialog.duplex import (
    AudioFrame,
    Decision,
    DuplexSession,
    ResponseDone,
    ResponseStarted,
    SpeechStarted,
    SpeechStopped,
    StopRequested,
    TranscriptDelta,
)
from .edgein_client import EdgeInRealtimeSession
from .edgein_server import EdgeInServer, EdgeInServerConfig
from .process_server import free_port

EDGEIN_SAMPLE_RATE = 24000
DEFAULT_BUNDLE_DIRNAME = "edgein-omni-2b-int8-ms"


class EdgeInError(RuntimeError):
    """EdgeIn 缺文件、启动失败或会话不可用。"""


class EdgeInDuplexEngine:
    sample_rate = EDGEIN_SAMPLE_RATE
    supports_proactive = False

    def __init__(self, settings: EdgeInSettings, models_root: Path):
        self.settings = settings
        self.models_root = Path(models_root)
        self.source_dir = Path(settings.source_dir)
        self.deps_dir = Path(settings.deps_dir)
        if settings.bundle_dir is None:
            self.bundle_dir = self.models_root / DEFAULT_BUNDLE_DIRNAME
        else:
            bundle = Path(settings.bundle_dir)
            self.bundle_dir = bundle if bundle.is_absolute() else self.models_root / bundle
        self.cuda_home = Path(settings.cuda_home)
        self.kernel_dir = Path(settings.kernel_dir)
        self.python = Path(settings.python) if settings.python else Path(sys.executable)
        self.launcher = Path(__file__).with_name("edgein_launcher.py")
        self._server: EdgeInServer | None = None
        self._work_dir: Path | None = None
        self._ws_url: str | None = None
        self._closed = False

    def start(self) -> None:
        if self._server is not None:
            return
        missing = [str(path) for path in (
            self.python, self.launcher, self.source_dir, self.deps_dir,
            self.bundle_dir, self.cuda_home,
        ) if not path.exists()]
        if missing:
            raise EdgeInError("路线 3/4 缺文件：" + "、".join(dict.fromkeys(missing)))
        self._work_dir = Path(tempfile.mkdtemp(prefix="rawpipe-edgein-"))
        port = self.settings.port or free_port(self.settings.host)
        config = EdgeInServerConfig(
            python=self.python,
            launcher=self.launcher,
            source_dir=self.source_dir,
            deps_dir=self.deps_dir,
            bundle_dir=self.bundle_dir,
            cuda_home=self.cuda_home,
            kernel_dir=self.kernel_dir,
            host=self.settings.host,
            port=port,
            threads=self.settings.threads,
            startup_timeout=self.settings.startup_timeout,
        )
        server = EdgeInServer(config, self._work_dir / "server.log")
        try:
            server.start()
        except Exception as exc:
            server.stop()
            shutil.rmtree(self._work_dir, ignore_errors=True)
            self._work_dir = None
            raise EdgeInError(f"EdgeIn 服务启动失败：{exc}") from exc
        self._server = server
        self._ws_url = config.base_url.replace("http://", "ws://", 1) + "/v1/realtime"

    @property
    def server_log(self) -> Path | None:
        return None if self._work_dir is None else self._work_dir / "server.log"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        server, work_dir = self._server, self._work_dir
        self._server = None
        self._work_dir = None
        self._ws_url = None
        if server is not None:
            server.stop()
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def open_session(self, *, config: SessionConfig) -> DuplexSession:
        if self._closed:
            raise EdgeInError("EdgeIn 引擎已经关闭")
        if self._server is None:
            self.start()
        assert self._ws_url is not None
        return EdgeInDuplexSession(self._ws_url, config)


class EdgeInDuplexSession:
    """一条 EdgeIn 会话；输入 16kHz，输出 24kHz。"""

    def __init__(self, url: str, config: SessionConfig, *, connect_fn=None):
        self.url = url
        self.config = config
        self._client = EdgeInRealtimeSession(
            url, input_rate=16000, output_rate=EDGEIN_SAMPLE_RATE, connect_fn=connect_fn)

    async def open(self) -> None:
        await self._client.open()

    async def feed(self, frame: bytes) -> None:
        await self._client.feed(frame)

    def events(self):
        return self._client.events()

    async def confirm_playback(self, played_samples: int) -> None:
        await self._client.confirm_playback(played_samples)

    async def close(self) -> None:
        await self._client.close()


@dataclass
class _FakeResponse:
    turn: int
    response_id: str
    text: str
    frames: int
    task: asyncio.Task | None = None


class FakeDuplexSession:
    """按输入音量触发回合的假全双工会话，用来测运行循环、轨迹和打断。"""

    def __init__(self, engine: "FakeDuplexEngine", config: SessionConfig):
        self.engine = engine
        self.config = config
        self.frames: list[bytes] = []
        self.confirmations: list[int] = []
        self._queue: asyncio.Queue = asyncio.Queue()
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        self._fed_frames = 0
        self._speech_frames = 0
        self._quiet_frames = 0
        self._in_speech = False
        self._turn = 0
        self._active_response: _FakeResponse | None = None

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._queue.put_nowait(None)

    async def feed(self, frame: bytes) -> None:
        if self._closed:
            return
        self.frames.append(frame)
        self._fed_frames += 1
        loud = rms_db(frame) > self.engine.voice_threshold
        if not self._in_speech:
            if loud:
                self._speech_frames += 1
                if self._speech_frames >= self.engine.speech_frames:
                    self._in_speech = True
                    self._quiet_frames = 0
                    self._speech_frames = 0
                    self._emit(SpeechStarted(
                        audio_start_ms=int(self._fed_frames * FRAME_SEC * 1000),
                        item_id=f"user_{self._turn + 1}"))
                    if self._active_response is not None:
                        self._interrupt()
            else:
                self._speech_frames = 0
        else:
            if loud:
                self._quiet_frames = 0
            else:
                self._quiet_frames += 1
                if self._quiet_frames >= self.engine.silence_frames:
                    self._in_speech = False
                    self._quiet_frames = 0
                    self._speech_frames = 0
                    self._emit(SpeechStopped(
                        audio_end_ms=int(self._fed_frames * FRAME_SEC * 1000),
                        item_id=f"user_{self._turn + 1}"))
                    if self._active_response is None and not self.engine.no_response:
                        if self.engine.ignore:
                            self._emit(Decision(
                                frame=self._fed_frames, playback=False, action="ignore",
                                probabilities={"answer": 0.1, "listen": 0.2, "ignore": 0.7}))
                        else:
                            self._start_response()

    async def events(self):
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    async def confirm_playback(self, played_samples: int) -> None:
        self.confirmations.append(played_samples)

    def _emit(self, event) -> None:
        self._queue.put_nowait(event)

    def _interrupt(self) -> None:
        response = self._active_response
        assert response is not None
        self._active_response = None
        if response.task is not None:
            response.task.cancel()
        self._emit(StopRequested(
            turn=response.turn, response_id=response.response_id,
            played_samples=None, emitted_samples=None, reason="yield"))
        self._emit(ResponseDone(
            turn=response.turn, response_id=response.response_id,
            status="cancelled", transcript=response.text, reason="yield"))

    def _start_response(self) -> None:
        self._turn += 1
        turn = self._turn
        response_id = f"fake_resp_{turn}"
        text = self.engine.replies[(turn - 1) % len(self.engine.replies)]
        frames = max(1, round(self.engine.reply_sec / PLAY_FRAME_SEC))
        response = _FakeResponse(turn=turn, response_id=response_id, text=text, frames=frames)
        self._active_response = response
        self._emit(ResponseStarted(turn=turn, response_id=response_id))
        self._emit(TranscriptDelta(response_id=response_id, text=text, delta=text))
        samples_per_frame = int(self.engine.sample_rate * PLAY_FRAME_SEC)
        pcm = np.full(samples_per_frame, 1000, dtype=np.int16).tobytes()
        sample = 0
        for _ in range(frames):
            self._emit(AudioFrame(
                response_id=response_id, pcm=pcm, rate=self.engine.sample_rate,
                sample_start=sample, sample_end=sample + samples_per_frame,
                turn=turn, item_id=f"fake_item_{turn}"))
            sample += samples_per_frame

        async def finish() -> None:
            await asyncio.sleep(frames * PLAY_FRAME_SEC)
            if self._active_response is response:
                self._active_response = None
                self._emit(ResponseDone(
                    turn=turn, response_id=response_id, status="completed", transcript=text))

        task = asyncio.create_task(finish())
        response.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


class FakeDuplexEngine:
    sample_rate = EDGEIN_SAMPLE_RATE
    supports_proactive = False

    def __init__(self, *, reply: str = "你好。", replies: list[str] | None = None,
                 reply_sec: float = 0.2, no_response: bool = False, ignore: bool = False,
                 speech_frames: int = 2, silence_frames: int = 3,
                 voice_threshold: float = -40.0):
        self.reply = reply
        self.replies = list(replies) if replies else [reply]
        self.reply_sec = reply_sec
        self.no_response = no_response
        self.ignore = ignore
        self.speech_frames = speech_frames
        self.silence_frames = silence_frames
        self.voice_threshold = voice_threshold
        self.sessions: list[FakeDuplexSession] = []

    def open_session(self, *, config: SessionConfig) -> FakeDuplexSession:
        session = FakeDuplexSession(self, config)
        self.sessions.append(session)
        return session

    def close(self) -> None:
        pass
