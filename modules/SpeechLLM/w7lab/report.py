"""W7 结果落盘：latency.jsonl、resources.csv、summary.md、meta.json。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .demo import TurnResult
from .duplex import DuplexChunkResult
from .metrics import ResourceSummary

_RESOURCE_INT_FIELDS = {
    "sample_count",
    "gpu_mem_peak_mib",
    "gpu_util_peak_pct",
}


def _turn_payload(turn: TurnResult) -> dict:
    timing = turn.timing
    return {
        "turn": turn.index + 1,
        "user_text": turn.user_text,
        "assistant_text": turn.assistant_text,
        "user_audio": str(turn.user_audio),
        "assistant_audio": str(turn.assistant_audio) if turn.assistant_audio else None,
        "round_dir": str(turn.round_dir),
        "speech_end_to_decode_ms": timing.speech_end_to_decode_ms,
        "first_audio_ms": timing.first_audio_ms,
        "last_audio_ms": timing.last_audio_ms,
        "tts_audio_sec": timing.tts_audio_sec,
        "tts_inference_ms": timing.tts_inference_ms,
        "tts_rtf_mean": timing.tts_rtf_mean,
        "tts_rtf_max": timing.tts_rtf_max,
        "tts_chunks": timing.tts_chunks,
        "prefill_ms": list(turn.prefill_ms),
        "prefill_mean_ms": (
            sum(turn.prefill_ms) / len(turn.prefill_ms) if turn.prefill_ms else None
        ),
        "decode_sec": turn.decode_sec,
    }


def _fmt(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _aggregate(payloads: list[dict], resources: ResourceSummary) -> dict:
    first = [item["first_audio_ms"] for item in payloads if item["first_audio_ms"] is not None]
    last = [item["last_audio_ms"] for item in payloads if item["last_audio_ms"] is not None]
    rtf = [item["tts_rtf_mean"] for item in payloads if item["tts_rtf_mean"] is not None]
    return {
        "turn_count": len(payloads),
        "first_audio_ms_min": min(first) if first else None,
        "first_audio_ms_mean": (sum(first) / len(first)) if first else None,
        "first_audio_ms_max": max(first) if first else None,
        "last_audio_ms_mean": (sum(last) / len(last)) if last else None,
        "tts_rtf_mean": (sum(rtf) / len(rtf)) if rtf else None,
        "gpu_mem_peak_mib": resources.gpu_mem_peak_mib,
        "process_cpu_peak_pct": resources.process_cpu_peak_pct,
    }


def _resource_lines(resources: ResourceSummary) -> list[str]:
    return [
        "",
        "## 资源",
        "",
        "| sample_count | gpu_mem_peak_mib | gpu_mem_mean_mib | gpu_util_peak_pct "
        "| gpu_util_mean_pct | process_cpu_peak_pct | process_cpu_mean_pct "
        "| process_rss_peak_mib |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| {count} | {mem_peak} | {mem_mean} | {util_peak} | {util_mean} | {cpu_peak} | {cpu_mean} | {rss} |".format(
            count=resources.sample_count,
            mem_peak=_fmt(resources.gpu_mem_peak_mib),
            mem_mean=_fmt(resources.gpu_mem_mean_mib),
            util_peak=_fmt(resources.gpu_util_peak_pct),
            util_mean=_fmt(resources.gpu_util_mean_pct),
            cpu_peak=_fmt(resources.process_cpu_peak_pct),
            cpu_mean=_fmt(resources.process_cpu_mean_pct),
            rss=_fmt(resources.process_rss_peak_mib),
        ),
        "",
    ]


def _summary_markdown(
    payloads: list[dict], resources: ResourceSummary, meta: dict, aggregate: dict
) -> str:
    lines = [
        "# W7 端到端模型实测",
        "",
        f"- 模型：{meta.get('model', 'unknown')}",
        f"- 生成时间：{meta.get('generated_at', '')}",
        f"- 轮数：{aggregate['turn_count']}",
        "",
        "## 延迟",
        "",
        "| turn | first_audio_ms | last_audio_ms | tts_audio_sec | tts_rtf_mean | tts_chunks | prefill_mean_ms | decode_sec |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in payloads:
        lines.append(
            "| {turn} | {first} | {last} | {audio} | {rtf} | {chunks} | {prefill} | {decode} |".format(
                turn=item["turn"],
                first=_fmt(item["first_audio_ms"]),
                last=_fmt(item["last_audio_ms"]),
                audio=_fmt(item["tts_audio_sec"], 2),
                rtf=_fmt(item["tts_rtf_mean"], 3),
                chunks=item["tts_chunks"],
                prefill=_fmt(item["prefill_mean_ms"]),
                decode=_fmt(item["decode_sec"], 2),
            )
        )
    lines.extend(_resource_lines(resources))
    return "\n".join(lines)


def _write_resources(path: Path, resources: ResourceSummary) -> None:
    resource_fields = [field.name for field in fields(ResourceSummary)]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resource_fields)
        writer.writeheader()
        writer.writerow(
            {name: ("" if value is None else value) for name, value in asdict(resources).items()}
        )


def write_payloads(
    run_dir: Path,
    payloads: Iterable[dict],
    resources: ResourceSummary,
    meta: dict,
) -> dict[str, Path]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payloads = sorted(payloads, key=lambda item: item["turn"])
    meta = dict(meta)
    meta.setdefault("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    aggregate = _aggregate(payloads, resources)

    latency_path = run_dir / "latency.jsonl"
    with open(latency_path, "w", encoding="utf-8") as handle:
        for item in payloads:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    resources_path = run_dir / "resources.csv"
    _write_resources(resources_path, resources)

    summary_path = run_dir / "summary.md"
    summary_path.write_text(
        _summary_markdown(payloads, resources, meta, aggregate), encoding="utf-8"
    )

    meta_path = run_dir / "meta.json"
    document = {**meta, "summary": aggregate}
    meta_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return {
        "latency": latency_path,
        "resources": resources_path,
        "summary": summary_path,
        "meta": meta_path,
    }


def write_results(
    run_dir: Path,
    turns: Iterable[TurnResult],
    resources: ResourceSummary,
    meta: dict,
) -> dict[str, Path]:
    return write_payloads(
        run_dir, [_turn_payload(turn) for turn in turns], resources, meta
    )


def write_duplex_result(
    run_dir: Path,
    chunks: Iterable[DuplexChunkResult],
    resources: ResourceSummary,
    meta: dict,
    tts_wavs: Iterable[Path],
) -> dict[str, Path]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    chunks = list(chunks)
    tts_wavs = [Path(path) for path in tts_wavs]
    meta = dict(meta)
    meta.setdefault("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    result_path = run_dir / "duplex.json"
    document = {
        "meta": meta,
        "resources": asdict(resources),
        "chunks": [asdict(chunk) for chunk in chunks],
        "tts_wavs": [str(path) for path in tts_wavs],
    }
    result_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    resources_path = run_dir / "resources.csv"
    _write_resources(resources_path, resources)

    speak_chunks = [chunk for chunk in chunks if chunk.speak]
    listen_chunks = [chunk for chunk in chunks if chunk.listen]
    lines = [
        "# W7 双工探测",
        "",
        f"- 模式：duplex_mode=true, media_type={meta['session']['media_type']}",
        f"- 分片：{len(chunks)}（speak {len(speak_chunks)} / listen {len(listen_chunks)}）",
        f"- TTS WAV：{len(tts_wavs)}",
        f"- 生成时间：{meta['generated_at']}",
    ]
    lines.extend(_resource_lines(resources))
    lines.extend(
        [
            "## speak 片段",
            "",
            "| chunk | decode_sec | text |",
            "|---:|---:|---|",
        ]
    )
    for chunk in speak_chunks:
        lines.append(
            f"| {chunk.index} | {chunk.decode_sec:.3f} | {chunk.text.replace('|', '/')} |"
        )
    lines.append("")
    summary_path = run_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return {"duplex": result_path, "resources": resources_path, "summary": summary_path}


def load_resources(path: Path) -> ResourceSummary:
    with open(path, encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    values = {}
    for field in fields(ResourceSummary):
        raw = row.get(field.name, "")
        if raw == "":
            values[field.name] = None
        elif field.name in _RESOURCE_INT_FIELDS:
            values[field.name] = int(raw)
        else:
            values[field.name] = float(raw)
    return ResourceSummary(**values)


def regenerate(run_dir: Path) -> dict[str, Path]:
    run_dir = Path(run_dir)
    payloads = [
        json.loads(line)
        for line in (run_dir / "latency.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    resources = load_resources(run_dir / "resources.csv")
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta.pop("summary", None)
    return write_payloads(run_dir, payloads, resources, meta)
