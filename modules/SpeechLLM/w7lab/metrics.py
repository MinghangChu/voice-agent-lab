"""服务端日志解析、延迟汇总与显存/CPU 采样。"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import psutil

_FIRST_AUDIO_RE = re.compile(r"首响时间.*?(\d+)ms")
_T2W_RE = re.compile(
    r"T2W[^:]*:\s*wav_(\d+)\.wav\s*\|\s*([\d.]+)s audio\s*\|\s*"
    r"([\d.]+)ms inference\s*\|\s*RTF=([\d.]+)\s*\|\s*t=(\d+)ms"
)
_OOM_RE = re.compile(r"out of memory|\boom\b|cuda error|failed to allocate", re.IGNORECASE)


@dataclass(frozen=True)
class TtsEvent:
    index: int
    audio_sec: float
    inference_ms: float
    rtf: float
    elapsed_ms: int


@dataclass(frozen=True)
class TurnTiming:
    speech_end_to_decode_ms: float
    first_audio_ms: float | None
    last_audio_ms: float | None
    tts_audio_sec: float
    tts_inference_ms: float
    tts_rtf_mean: float | None
    tts_rtf_max: float | None
    tts_chunks: int


def parse_first_audio_ms(lines: Iterable[str]) -> int | None:
    for line in lines:
        match = _FIRST_AUDIO_RE.search(line)
        if match:
            return int(match.group(1))
    return None


def parse_tts_events(lines: Iterable[str]) -> list[TtsEvent]:
    events = []
    for line in lines:
        match = _T2W_RE.search(line)
        if not match:
            continue
        events.append(
            TtsEvent(
                index=int(match.group(1)),
                audio_sec=float(match.group(2)),
                inference_ms=float(match.group(3)),
                rtf=float(match.group(4)),
                elapsed_ms=int(match.group(5)),
            )
        )
    return sorted(events, key=lambda event: event.elapsed_ms)


def has_oom(lines: Iterable[str]) -> bool:
    return any(_OOM_RE.search(line) for line in lines)


def summarize_turn(
    events: Sequence[TtsEvent], *, speech_end_to_decode_ms: float
) -> TurnTiming:
    if not events:
        return TurnTiming(speech_end_to_decode_ms, None, None, 0.0, 0.0, None, None, 0)
    first_decode = min(event.elapsed_ms for event in events)
    last_decode = max(event.elapsed_ms for event in events)
    audio_sec = sum(event.audio_sec for event in events)
    inference_ms = sum(event.inference_ms for event in events)
    return TurnTiming(
        speech_end_to_decode_ms=speech_end_to_decode_ms,
        first_audio_ms=first_decode + speech_end_to_decode_ms,
        last_audio_ms=last_decode + speech_end_to_decode_ms,
        tts_audio_sec=audio_sec,
        tts_inference_ms=inference_ms,
        tts_rtf_mean=(inference_ms / (audio_sec * 1000.0)) if audio_sec > 0 else None,
        tts_rtf_max=max(event.rtf for event in events),
        tts_chunks=len(events),
    )


@dataclass(frozen=True)
class ResourceSample:
    gpu_mem_mib: int | None = None
    gpu_util_pct: int | None = None
    process_cpu_pct: float | None = None
    process_rss_mib: float | None = None


@dataclass(frozen=True)
class ResourceSummary:
    sample_count: int
    gpu_mem_peak_mib: int | None
    gpu_mem_mean_mib: float | None
    gpu_util_peak_pct: int | None
    gpu_util_mean_pct: float | None
    process_cpu_peak_pct: float | None
    process_cpu_mean_pct: float | None
    process_rss_peak_mib: float | None

    @classmethod
    def from_samples(cls, samples: Sequence[ResourceSample]) -> "ResourceSummary":
        def values(attr: str) -> list[float]:
            return [getattr(sample, attr) for sample in samples if getattr(sample, attr) is not None]

        gpu_mem = values("gpu_mem_mib")
        gpu_util = values("gpu_util_pct")
        cpu = values("process_cpu_pct")
        rss = values("process_rss_mib")
        return cls(
            sample_count=len(samples),
            gpu_mem_peak_mib=int(max(gpu_mem)) if gpu_mem else None,
            gpu_mem_mean_mib=(sum(gpu_mem) / len(gpu_mem)) if gpu_mem else None,
            gpu_util_peak_pct=int(max(gpu_util)) if gpu_util else None,
            gpu_util_mean_pct=(sum(gpu_util) / len(gpu_util)) if gpu_util else None,
            process_cpu_peak_pct=max(cpu) if cpu else None,
            process_cpu_mean_pct=(sum(cpu) / len(cpu)) if cpu else None,
            process_rss_peak_mib=max(rss) if rss else None,
        )


def parse_gpu_line(line: str) -> tuple[int, int] | None:
    parts = [part.strip() for part in line.strip().split(",")]
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def read_gpu() -> tuple[int, int] | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    line = result.stdout.splitlines()[0] if result.stdout.strip() else ""
    return parse_gpu_line(line)


class ProcessTreeReader:
    """按相邻两次采样的 CPU 时间差算进程树利用率，RSS 取直接读数。"""

    def __init__(self) -> None:
        self._last_cpu: dict[int, float] = {}
        self._last_wall: float | None = None

    def __call__(self, pid: int) -> tuple[float, float] | None:
        try:
            root = psutil.Process(pid)
            processes = [root, *root.children(recursive=True)]
        except (psutil.Error, OSError):
            return None
        wall = time.monotonic()
        cpu_by_pid: dict[int, float] = {}
        rss_bytes = 0
        for process in processes:
            try:
                times = process.cpu_times()
                rss_bytes += process.memory_info().rss
            except (psutil.Error, OSError):
                continue
            cpu_by_pid[process.pid] = times.user + times.system
        cpu_pct = 0.0
        if self._last_wall is not None and wall > self._last_wall and cpu_by_pid:
            elapsed = wall - self._last_wall
            delta = sum(
                max(0.0, total - self._last_cpu.get(proc_pid, total))
                for proc_pid, total in cpu_by_pid.items()
            )
            cpu_pct = delta / elapsed * 100.0
        self._last_cpu = cpu_by_pid
        self._last_wall = wall
        return cpu_pct, rss_bytes / (1024 * 1024)


class ResourceSampler:
    """固定间隔采样 GPU 与进程树；stop() 时返回汇总。"""

    def __init__(
        self,
        pid: int | None,
        *,
        interval: float = 0.1,
        gpu_reader: Callable[[], tuple[int, int] | None] = read_gpu,
        process_reader: Callable[[int], tuple[float, float] | None] | None = None,
    ):
        self.pid = pid
        self.interval = interval
        self._gpu_reader = gpu_reader
        self._process_reader = process_reader or ProcessTreeReader()
        self._samples: list[ResourceSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> ResourceSample:
        try:
            gpu = self._gpu_reader()
        except Exception:  # noqa: BLE001 - 采样失败不能中断对话
            gpu = None
        try:
            process = self._process_reader(self.pid) if self.pid is not None else None
        except Exception:  # noqa: BLE001
            process = None
        return ResourceSample(
            gpu_mem_mib=gpu[0] if gpu else None,
            gpu_util_pct=gpu[1] if gpu else None,
            process_cpu_pct=process[0] if process else None,
            process_rss_mib=process[1] if process else None,
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            self._samples.append(self._sample())
            self._stop.wait(self.interval)

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def start(self) -> None:
        if self._thread is not None:
            return
        if self.pid is not None:
            self._process_reader(self.pid)  # 建立 CPU 时间基线
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> ResourceSummary:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        return ResourceSummary.from_samples(self._samples)

    def __enter__(self) -> "ResourceSampler":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()
