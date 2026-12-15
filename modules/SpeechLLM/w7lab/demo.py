"""多轮端到端语音对话编排：WAV 输入、SSE 文本、TTS WAV 输出与计时。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .audio import (
    concat_audio_files,
    read_tts_wavs,
    split_wav_16k,
    tts_wav_files,
    write_audio,
)
from rawpipe.services.omni_client import OmniClient
from .metrics import TurnTiming, parse_tts_events, summarize_turn


class DemoError(RuntimeError):
    """对话流程失败，或 TTS 没有产生可收听的音频。"""


@dataclass(frozen=True)
class TurnInput:
    audio: Path
    text: str = ""


@dataclass(frozen=True)
class TurnResult:
    index: int
    user_audio: Path
    user_text: str
    assistant_audio: Path | None
    assistant_text: str
    round_dir: Path
    timing: TurnTiming
    prefill_ms: tuple[float, ...]
    decode_sec: float


def _wav_index(path: Path) -> int | None:
    try:
        return int(path.stem.split("_", 1)[1])
    except (IndexError, ValueError):
        return None


def _generation_done_index(round_dir: Path) -> int | None:
    flag = Path(round_dir) / "tts_wav" / "generation_done.flag"
    try:
        text = flag.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def wait_for_tts_complete(
    round_dir: Path, *, quiet_sec: float = 0.75, timeout: float = 120.0
) -> list[Path]:
    """等待 TTS 输出完成；优先用服务端 generation_done.flag，缺失时按数量稳定兜底。"""

    started = time.monotonic()
    last_count = -1
    last_change = started
    while True:
        files = tts_wav_files(round_dir)
        now = time.monotonic()
        if len(files) != last_count:
            last_count = len(files)
            last_change = now
        expected_last = _generation_done_index(round_dir)
        if files and expected_last is not None:
            indices = {_wav_index(path) for path in files}
            if expected_last in indices:
                return files
        if files and expected_last is None and now - last_change >= quiet_sec:
            return files
        if now - started >= timeout:
            if files:
                return files
            raise DemoError(f"{round_dir}: no TTS audio within {timeout:.0f}s")
        time.sleep(0.02)


def _read_log_lines(log_path: Path) -> list[str]:
    try:
        return Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def run_dialogue(
    client: OmniClient,
    turns: Iterable[TurnInput],
    server_output_dir: Path,
    log_path: Path,
    *,
    quiet_sec: float = 0.75,
    tts_timeout: float = 120.0,
    on_turn: Callable[[TurnResult], None] | None = None,
) -> list[TurnResult]:
    server_output_dir = Path(server_output_dir)
    results: list[TurnResult] = []
    for index, item in enumerate(turns):
        turn_dir = server_output_dir / f"turn_{index:03d}"
        chunks = split_wav_16k(
            item.audio, turn_dir / "input_chunks", prefix=f"turn{index:02d}"
        )

        prefill_ms: list[float] = []
        for cnt, chunk in enumerate(chunks, start=1):
            started = time.monotonic()
            client.prefill(chunk, cnt=cnt)
            prefill_ms.append((time.monotonic() - started) * 1000.0)

        speech_end = time.monotonic()
        decode_start = time.monotonic()
        text_parts: list[str] = []
        for event in client.decode(round_idx=index):
            if event.content:
                text_parts.append(event.content)
        decode_sec = time.monotonic() - decode_start

        round_dir = server_output_dir / f"round_{index:03d}"
        wait_for_tts_complete(round_dir, quiet_sec=quiet_sec, timeout=tts_timeout)
        samples, sample_rate = read_tts_wavs(round_dir)
        assistant_audio = turn_dir / "assistant.wav"
        write_audio(assistant_audio, samples, sample_rate)

        events = [
            event
            for event in parse_tts_events(_read_log_lines(log_path))
            if event.index // 1000 == index
        ]
        timing = summarize_turn(
            events, speech_end_to_decode_ms=(decode_start - speech_end) * 1000.0
        )
        result = TurnResult(
            index=index,
            user_audio=Path(item.audio),
            user_text=item.text,
            assistant_audio=assistant_audio,
            assistant_text="".join(text_parts).strip(),
            round_dir=round_dir,
            timing=timing,
            prefill_ms=tuple(prefill_ms),
            decode_sec=decode_sec,
        )
        results.append(result)
        if on_turn is not None:
            on_turn(result)
    return results


def _format_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def write_dialogue(turns: list[TurnResult], output_dir: Path) -> tuple[Path, Path]:
    """生成按顺序拼接的 dialogue.wav 与逐轮转写 dialogue.md。"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for turn in turns:
        files.append(turn.user_audio)
        if turn.assistant_audio is not None:
            files.append(turn.assistant_audio)
    if not files:
        raise DemoError("no audio to write")
    audio_path = output_dir / "dialogue.wav"
    concat_audio_files(files, audio_path, sample_rate=24000)

    lines = ["# W7 端到端对话", ""]
    for turn in turns:
        rtf = (
            "n/a"
            if turn.timing.tts_rtf_mean is None
            else f"{turn.timing.tts_rtf_mean:.3f}"
        )
        lines.extend(
            [
                f"## Turn {turn.index + 1}",
                "",
                f"- 用户：{turn.user_text}",
                f"- 助手：{turn.assistant_text}",
                f"- first_audio_ms: {_format_ms(turn.timing.first_audio_ms)}",
                f"- last_audio_ms: {_format_ms(turn.timing.last_audio_ms)}",
                f"- tts_audio_sec: {turn.timing.tts_audio_sec:.2f}",
                f"- tts_rtf_mean: {rtf}",
                f"- tts_chunks: {turn.timing.tts_chunks}",
                "",
            ]
        )
    text_path = output_dir / "dialogue.md"
    text_path.write_text("\n".join(lines), encoding="utf-8")
    return audio_path, text_path
